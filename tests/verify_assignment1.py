import ast
import json
import os
import pickle as pkl
import time
from pathlib import Path

import tvm
import tvm.testing
from tvm import relax, te, topi
try:
    from tvm.script import tir as T
except ImportError:
    from tvm.script import tirx as T

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision import transforms


def load_notebook_defs(nb_path: Path, namespace: dict):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    todo_hits = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "# TODO" in src:
            todo_hits.append(idx)
        cleaned = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        if not cleaned.strip():
            continue
        tree = ast.parse(cleaned)
        kept = [
            node
            for node in tree.body
            if (
                isinstance(node, ast.FunctionDef)
                and node.name not in ("before_inline", "before_fuse")
            )
            or isinstance(node, ast.ClassDef)
            or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id in ("batch_size", "input_shape", "class_names")
                    for t in node.targets
                )
            )
        ]
        if kept:
            mod_ast = ast.Module(body=kept, type_ignores=[])
            exec(compile(mod_ast, f"{nb_path.name}#cell{idx}", "exec"), namespace)
    assert not todo_hits, f"Unfinished TODO cells in {nb_path}: {todo_hits}"


def eval_accuracy(predict_fn, test_loader):
    correct = 0
    total = 0
    for data, label in test_loader:
        out = predict_fn(data)
        pred = np.argmax(out, axis=1)
        correct += int(np.sum(pred == label.numpy()))
        total += int(label.shape[0])
    return correct, total, 100.0 * correct / total


def bench_vm(rt_mod, sample_np, to_nd, warmup=10, repeat=50):
    nd = to_nd(sample_np)
    for _ in range(warmup):
        rt_mod["main"](nd)
    t0 = time.perf_counter()
    for _ in range(repeat):
        rt_mod["main"](nd)
    return (time.perf_counter() - t0) * 1000.0 / repeat


def main():
    os.makedirs("results", exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    nb_path = root / "assignment" / "assignment1.ipynb"
    weights_path = root / "fasionmnist_mlp_assignment_params.pkl"
    assert weights_path.exists(), f"Missing pretrained weights: {weights_path}"
    weight_map = pkl.load(open(weights_path, "rb"))

    ns = {
        "np": np,
        "pkl": pkl,
        "torch": torch,
        "F": F,
        "nn": nn,
        "torchvision": torchvision,
        "transforms": transforms,
        "tvm": tvm,
        "topi": topi,
        "relax": relax,
        "te": te,
        "T": T,
        "weight_map": weight_map,
    }
    load_notebook_defs(nb_path, ns)

    batch_size = ns["batch_size"]
    torch_model = ns["pytorch_model"]()
    torch_model.eval()
    to_nd = ns["_to_tvm_nd"]

    test_data = torchvision.datasets.FashionMNIST(
        str(root / "data"),
        download=True,
        train=False,
        transform=transforms.Compose([transforms.ToTensor()]),
    )
    full_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)
    subset_data = torch.utils.data.Subset(test_data, list(range(400)))
    subset_loader = torch.utils.data.DataLoader(subset_data, batch_size=batch_size, shuffle=False)

    # 1. PyTorch baseline on full 10,000 FashionMNIST test images
    with torch.no_grad():
        pt_correct, pt_total, pt_acc = eval_accuracy(lambda x: torch_model(x).numpy(), full_loader)
    print(f"[PyTorch Baseline] {pt_correct}/{pt_total} ({pt_acc:.2f}%)")
    assert pt_acc >= 82.0, f"Unexpectedly low pretrained PyTorch accuracy: {pt_acc}"

    # 2. Section 2: emit_te Relax IRModule
    print("[DEBUG] calling create_model_via_emit_te", flush=True)
    mod_te = ns["create_model_via_emit_te"]()
    print("[DEBUG] created mod_te:", [gv.name_hint for gv in mod_te.get_global_vars()], flush=True)
    print("[DEBUG] compiling mod_te with target='llvm'", flush=True)
    vm_te = ns["build_mod"](mod_te)
    print("[DEBUG] built vm_te:", type(vm_te), flush=True)
    max_diff_te = 0.0
    with torch.no_grad():
        for data, _ in subset_loader:
            out_pt = torch_model(data).numpy()
            out_rx = vm_te["main"](to_nd(data.numpy())).numpy()
            diff = float(np.max(np.abs(out_pt - out_rx)))
            max_diff_te = max(max_diff_te, diff)
            tvm.testing.assert_allclose(out_pt, out_rx, rtol=1e-4, atol=1e-5)
    te_correct, te_total, te_acc = eval_accuracy(
        lambda x: vm_te["main"](to_nd(x.numpy())).numpy(), full_loader
    )
    print(f"[Section 2 emit_te] full_acc={te_acc:.2f}% ({te_correct}/{te_total}), max_abs_diff={max_diff_te:.3e}")
    assert te_correct == pt_correct

    # 3. Section 3: Vendor library (external PyTorch conv2d)
    mod_ext = ns["create_model_with_torch_func"]()
    vm_ext = ns["build_mod"](mod_ext)
    max_diff_ext = 0.0
    with torch.no_grad():
        for data, _ in subset_loader:
            out_pt = torch_model(data).numpy()
            out_rx = vm_ext["main"](to_nd(data.numpy())).numpy()
            diff = float(np.max(np.abs(out_pt - out_rx)))
            max_diff_ext = max(max_diff_ext, diff)
            tvm.testing.assert_allclose(out_pt, out_rx, rtol=1e-4, atol=1e-5)
    ext_script = mod_ext.script()
    assert "env.conv2d" in ext_script
    print(f"[Section 3 external torch_conv2d] max_abs_diff={max_diff_ext:.3e}")

    # 4. Section 4: TensorIR Schedule on conv2d_nchw
    sch = ns["schedule_conv2d_in_mod"](mod_te)
    sch_script = sch.mod.script()
    (Path("results") / "scheduled_mod.py").write_text(sch_script, encoding="utf-8")
    assert "T.parallel(2704)" in sch_script, "Expected T.parallel(2704) in scheduled conv2d"
    assert "T.unroll(8)" in sch_script, "Expected T.unroll(8) in scheduled conv2d"
    assert "T.vectorized(4)" in sch_script, "Expected T.vectorized(4) in scheduled conv2d"
    assert "conv2d_nchw_init" in sch_script and "conv2d_nchw_update" in sch_script

    vm_sch = ns["build_mod"](sch.mod)
    max_diff_sch = 0.0
    with torch.no_grad():
        for data, _ in subset_loader:
            out_pt = torch_model(data).numpy()
            out_rx = vm_sch["main"](to_nd(data.numpy())).numpy()
            diff = float(np.max(np.abs(out_pt - out_rx)))
            max_diff_sch = max(max_diff_sch, diff)
            tvm.testing.assert_allclose(out_pt, out_rx, rtol=1e-4, atol=1e-5)
    sch_correct, sch_total, sch_acc = eval_accuracy(
        lambda x: vm_sch["main"](to_nd(x.numpy())).numpy(), full_loader
    )
    assert sch_correct == pt_correct

    sample_batch = next(iter(subset_loader))[0].numpy()
    ms_before = bench_vm(vm_te, sample_batch, to_nd)
    ms_after = bench_vm(vm_sch, sample_batch, to_nd)
    ms_ext = bench_vm(vm_ext, sample_batch, to_nd)
    speedup = ms_before / ms_after if ms_after > 0 else 0.0
    print(
        f"[Section 4 scheduled conv2d] full_acc={sch_acc:.2f}% ({sch_correct}/{sch_total}), "
        f"max_abs_diff={max_diff_sch:.3e}, before={ms_before:.3f}ms, after={ms_after:.3f}ms, "
        f"ext_torch={ms_ext:.3f}ms, speedup={speedup:.2f}x"
    )

    summary = {
        "tvm_version": tvm.__version__,
        "torch_version": torch.__version__,
        "pytorch_baseline": {"correct": pt_correct, "total": pt_total, "accuracy_pct": round(pt_acc, 4)},
        "section2_emit_te": {
            "correct": te_correct,
            "total": te_total,
            "accuracy_pct": round(te_acc, 4),
            "max_abs_diff_400": max_diff_te,
            "latency_ms": round(ms_before, 4),
        },
        "section3_vendor_torch_conv2d": {
            "external_func": "env.conv2d",
            "max_abs_diff_400": max_diff_ext,
            "latency_ms": round(ms_ext, 4),
        },
        "section4_scheduled_conv2d": {
            "correct": sch_correct,
            "total": sch_total,
            "accuracy_pct": round(sch_acc, 4),
            "max_abs_diff_400": max_diff_sch,
            "has_parallel_2704": "T.parallel(2704)" in sch_script,
            "has_unroll_8": "T.unroll(8)" in sch_script,
            "has_vectorized_4": "T.vectorized(4)" in sch_script,
            "has_decomposed_init_update": ("conv2d_nchw_init" in sch_script and "conv2d_nchw_update" in sch_script),
            "latency_ms": round(ms_after, 4),
            "speedup_vs_unscheduled": round(speedup, 3),
        },
        "status": "PASS",
    }
    (Path("results") / "mlc-a1-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("MLC_ASSIGNMENT1_VERIFIED")


if __name__ == "__main__":
    main()
