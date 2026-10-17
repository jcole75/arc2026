"""CPU equivalence to the pinned stock preparation; no CUDA kernel execution."""
import ast
import copy
import hashlib
import logging
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from typing import Callable

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c24_sglang_canary as canary
import c24_sglang_prune as prune

STOCK = Path("/tmp/c24-build-env/lib/python3.12/site-packages/sglang")


def extract(path, names, scope):
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)


@pytest.fixture
def stock_fp4(monkeypatch):
    path = STOCK / "srt/layers/quantization/marlin_utils_fp4.py"
    if not path.is_file():
        pytest.skip("pinned stock-wheel source fixture absent; run C26 CPU audit environment first")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == canary.MARLIN_FP4_SHA
    for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.quantization"):
        pkg = ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)
    fp4 = ModuleType("sglang.srt.layers.quantization.marlin_utils_fp4")
    fp4.__file__ = str(path)
    fp4.__dict__.update(torch=torch, Callable=Callable, logger=logging.getLogger(__name__))
    fp4.marlin_make_workspace = lambda device, blocks: torch.zeros(58 * blocks, dtype=torch.int, device=device)
    # Deterministic stand-in for the CUDA kernel: the test exercises exactly the
    # same transposed inputs and expert ordering in stock and C26. It does not
    # claim to execute or numerically qualify Marlin's CUDA kernel on L4.
    def repack(*, b_q_weight, perm, size_k, size_n, num_bits):
        assert num_bits == 4 and b_q_weight.dtype == torch.int32
        assert b_q_weight.is_contiguous() and perm.numel() == 0
        return b_q_weight.reshape(size_k // 16, size_n * 2).flip(1)
    fp4.gptq_marlin_repack = repack
    extract(STOCK / "srt/layers/quantization/marlin_utils.py",
        ["get_scale_perms", "marlin_permute_scales", "marlin_permute_bias"], fp4.__dict__)
    extract(path, ["nvfp4_marlin_process_scales", "nvfp4_marlin_process_global_scale",
        "_repack_moe_fp4_weight_for_marlin", "_permute_moe_fp4_scales_for_marlin",
        "prepare_moe_nvfp4_layer_for_marlin"], fp4.__dict__)
    monkeypatch.setitem(sys.modules, fp4.__name__, fp4)
    monkeypatch.setattr(sys.modules["sglang.srt.layers.quantization"], "marlin_utils_fp4", fp4, raising=False)
    return fp4


def layer(dtype, experts=64):
    obj = torch.nn.Module()
    obj.params_dtype = dtype
    obj.quant_config = SimpleNamespace(group_size=16)
    obj.moe_runner_config = SimpleNamespace(is_gated=True)
    obj.intermediate_size_per_partition = 640
    obj.layer_name = "cpu-equivalence"
    rng = torch.Generator().manual_seed(260016)
    for prefix, n, k in (("w13", 1280, 2560), ("w2", 2560, 640)):
        obj.register_parameter(prefix + "_weight", torch.nn.Parameter(
            torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=rng), requires_grad=False))
        values = torch.randint(1, 64, (experts, n, k // 16), generator=rng).float() / 16
        obj.register_parameter(prefix + "_weight_scale", torch.nn.Parameter(values.to(torch.float8_e4m3fn), requires_grad=False))
        obj.register_parameter(prefix + "_weight_scale_2", torch.nn.Parameter(
            torch.rand(experts, generator=rng), requires_grad=False))
        obj.register_parameter(prefix + "_blockscale_swizzled", torch.nn.Parameter(
            torch.zeros_like(getattr(obj, prefix + "_weight_scale")), requires_grad=False))
    return obj


class ScratchTracker(TorchDispatchMode):
    def __init__(self, model):
        super().__init__()
        self.existing = {p.untyped_storage()._cdata for p in model.parameters()}
        self.new = {}
        self.max_allocation = self.peak_live = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        def visit(value):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                key = storage._cdata
                if key not in self.existing and key not in self.new:
                    size = storage.nbytes()
                    self.new[key] = (StorageWeakRef(storage), size)
                    self.max_allocation = max(self.max_allocation, size)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
        visit(result)
        self.new = {k: v for k, v in self.new.items() if not v[0].expired()}
        self.peak_live = max(self.peak_live, sum(size for _, size in self.new.values()))
        return result


@pytest.mark.parametrize("dtype,experts", [(torch.bfloat16, 96), (torch.float16, 64)])
def test_stock_equivalence_storage_reuse_and_bounded_scratch(stock_fp4, dtype, experts, monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        actual = layer(dtype, experts)
        expected = copy.deepcopy(actual)
        stock_tracker = ScratchTracker(expected)
        with stock_tracker:
            stock_fp4.prepare_moe_nvfp4_layer_for_marlin(expected)
        original = {name: p.untyped_storage()._cdata for name, p in actual.named_parameters()}
        # Keep the real staging context's original data references alive during
        # processing, exactly as the CUDA loader does with cpu_offload_gb=0.
        staging = runpy.run_path(str(STOCK / "srt/model_loader/post_load.py"))["stage_module_for_post_load"]
        tracker = ScratchTracker(actual)
        def forbidden(*a, **kw):
            raise AssertionError("C26 must never stack experts or initialize CUDA")
        monkeypatch.setattr(torch, "stack", forbidden)
        monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
        with staging(actual, torch.device("cpu")), tracker:
            canary.repack_nvfp4_moe_in_place(actual)
        for prefix in ("w13", "w2"):
            for suffix in ("weight", "weight_scale", "weight_scale_2"):
                a, b = getattr(actual, prefix + "_" + suffix), getattr(expected, prefix + "_" + suffix)
                assert a.shape == b.shape and a.dtype == b.dtype
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for suffix in ("weight", "weight_scale"):
                name = prefix + "_" + suffix
                assert getattr(actual, name).untyped_storage()._cdata == original[name]
            assert not hasattr(actual, prefix + "_blockscale_swizzled")
        # 1.5625 MiB/expert; neither a full-layer output nor a BF16 scale layer.
        assert tracker.max_allocation <= 1280 * 2560 // 2
        assert tracker.peak_live <= 4 * 2**20
        print(dict(dtype=str(dtype), experts=experts, max_new_allocation=tracker.max_allocation,
                   peak_new_live_storage=tracker.peak_live,
                   stock_max_new_allocation=stock_tracker.max_allocation,
                   stock_peak_new_live_storage=stock_tracker.peak_live))
        with pytest.raises(ValueError, match="already been repacked"):
            canary.repack_nvfp4_moe_in_place(actual)
    finally:
        torch.set_num_threads(old_threads)


def test_frozen_deeper_masks_match_ready_receipt():
    root = Path("/tmp/c26-20261016/masks")
    if not root.is_dir():
        pytest.skip("read-only GH200 mask copies absent")
    import json
    ready = json.loads((root / "READY.json").read_text())
    for tag, experts in (("25", 384), ("375", 320), ("50", 256)):
        plan = prune.load_plan(root / f"prune{tag}.json", ready["masks"][tag]["sha256"])
        assert plan["count"] == experts


def test_meta_inventory_agrees_with_runtime_budget():
    import json
    root = Path("/tmp/c26-20261016/inventory-v3")
    if not (root / "summary.json").is_file():
        pytest.skip("full C26 CPU/meta audit fixture absent")
    summary = json.loads((root / "summary.json").read_text())
    assert len(summary["cases"]) == 24
    for case in summary["cases"]:
        if case["variant"] != "c26":
            continue
        budget = canary.memory_budget(case["experts"])
        assert case["final_gpu_bytes"] == budget["final_tensor_bytes"]
        assert case["original_storage_retained_after_gc_bytes"] == 0
        n, unit, pool = budget["operational_resident_59k"], budget["stream_bytes_at_59k"], budget["cache_and_state_bytes"]
        assert n * unit <= pool < (n + 1) * unit
        assert n == {384: 8, 320: 12, 256: 17}[case["experts"]]
        data = json.loads((root / case["file"]).read_text())
        assert not any("mtp" in r["name"] or "visual" in r["name"] for r in data["postprocessed"]["tensors"])


def test_repack_receipts_require_all_layers_ranks_and_final_encoding():
    import json
    rows = [dict(pid=pid, layer=f"model.language_model.layers.{i}.mlp.experts",
        storage_reused=dict(w13_weight=True, w13_scale=True, w2_weight=True, w2_scale=True),
        weight_dtype="torch.int32", scale_dtype="torch.float8_e4m3fn") for pid in range(4) for i in range(48)]
    native = "\n".join("C26_MARLIN_REPACK " + json.dumps(r) for r in rows)
    assert len(canary.repack_receipts(native)) == 192
    with pytest.raises(ValueError, match="48"):
        canary.repack_receipts("\n".join(native.splitlines()[:-1]))
    with pytest.raises(ValueError, match="encoding"):
        canary.repack_receipts(native.replace('"torch.float8_e4m3fn"', '"torch.bfloat16"', 1))
