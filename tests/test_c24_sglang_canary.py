"""CPU-only contracts for C24 pruning, rates, inline build and owned teardown."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c24_sglang_canary as canary
import c24_sglang_prune as prune
import build_c24_sglang_notebook as builder


class Router:
    def __init__(self, ids=None):
        self.ids = list(range(512)) if ids is None else ids
        self.shape = (len(self.ids), 2560)

    def __getitem__(self, ids):
        return Router([self.ids[i] for i in ids])

    def copy(self):
        return Router(list(self.ids))


def plan():
    return prune.load_plan(ROOT / "configs/flashnext/prune12_csaky_20260928.json")


def test_complete_pruning_preserves_expert_identity_and_router_order():
    p = plan()
    assert p["count"] == 448
    def weights():
        for layer in range(48):
            yield f"model.language_model.layers.{layer}.mlp.gate.weight", Router()
            for e in range(512):
                # All tensor suffixes use the same retained-ID mapping.
                for suffix in ("gate_proj.weight", "up_proj.weight_scale", "down_proj.weight_scale_2"):
                    yield f"model.language_model.layers.{layer}.mlp.experts.{e}.{suffix}", (layer, e, suffix)
        yield "mtp.layers.0.mlp.experts.0.gate_proj.weight", "omitted"
        yield "model.visual.weight", "omitted"
        yield "lm_head.weight", "preserved"
    count = 0
    routers = 0
    for name, value in prune.filter_weights(weights(), p):
        if ".gate.weight" in name:
            layer = int(name.split("layers.")[1].split(".")[0])
            assert value.ids == p["kept"][layer]
            routers += 1
        elif ".experts." in name:
            old_layer, old_e, suffix = value
            new = int(name.split(".experts.")[1].split(".")[0])
            assert p["kept"][old_layer][new] == old_e
            assert name.endswith(suffix)
            count += 1
        else:
            assert (name, value) == ("lm_head.weight", "preserved")
    assert routers == 48 and count == 48 * 448 * 3


def test_mask_is_frozen_and_supports_explicit_prune25(tmp_path):
    source = ROOT / "configs/flashnext/prune12_csaky_20260928.json"
    with pytest.raises(ValueError):
        prune.load_plan(source, "0" * 64)
    obj = json.loads(source.read_text())
    obj["pruned_per_layer"] = 128
    obj["pruned"] = {str(i): list(range(128)) for i in range(48)}
    path = tmp_path / "synthetic-test-only-prune25.json"
    path.write_text(json.dumps(obj))
    p = prune.load_plan(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert p["count"] == 384 and p["kept"][47][0] == 128
    obj["pruned"]["0"][-1] = 0
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        prune.load_plan(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_incomplete_loader_stream_fails():
    with pytest.raises(ValueError, match="incomplete"):
        list(prune.filter_weights([("lm_head.weight", object())], plan()))


def test_source_patches_compile_and_reject_drift():
    root = Path("/tmp/c24-source-audit-20261016/sglang")
    if not root.exists():
        pytest.skip("rerun c24_source_audit.py to obtain pinned source fixtures")
    model = (root / "srt/models/qwen4_exp.py").read_text()
    result = prune.patch_model(model)
    assert "weights = filter_weights(weights)" in result
    assert len(result.splitlines()) == len(model.splitlines()) + 5
    qsa = (root / "srt/layers/attention/qwen_sparse_attn_backend.py").read_text()
    observed = canary.patch_qsa(qsa)
    compile(observed, "qsa.py", "exec")
    assert "k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn" in observed
    moe = (root / "srt/layers/quantization/modelopt_quant.py").read_text()
    observed_moe = canary.patch_moe(moe)
    assert "C24_MOE_MARLIN" in observed_moe and "torch.int32" in observed_moe
    with pytest.raises(ValueError):
        canary.patch_moe(moe + "\n")
    with pytest.raises(ValueError):
        prune.patch_model(model + "\n")
    with pytest.raises(ValueError):
        canary.patch_qsa(qsa + "\n")


def metric_text():
    rows = []
    for suffix in ("num_running_reqs", "num_queue_reqs", "num_retracted_requests_total",
                   "full_token_usage", "token_usage", "kv_used_tokens", "kv_available_tokens",
                   "mamba_used_tokens", "decode_sum_seq_lens"):
        rows.append(f'sglang:{suffix}{{model_name="test",priority=""}} 4')
    rows += ['sglang:realtime_tokens_total{model_name="test",mode="decode"} 1000',
             'sglang:realtime_tokens_total{model_name="test",mode="prefill"} 999999',
             'sglang:num_running_reqs{model_name="test",priority="1"} 2']
    return "\n".join(rows)


def test_metrics_do_not_count_prefill_or_double_count_ranks():
    m = canary.parse_metrics(metric_text())
    assert m["tokens"] == 1000 and m["running"] == 4
    with pytest.raises(ValueError, match="one DP1"):
        canary.parse_metrics(metric_text() + '\nsglang:realtime_tokens_total{model_name="other",mode="decode"} 1000')
    with pytest.raises(ValueError):
        canary.parse_metrics("")


def test_rates_include_partial_requests_and_report_all_windows():
    samples = [dict(unix=1000 + t, tokens=10 * t, retractions=t // 300, running=2, queued=6,
                    kv_usage=.8, decode_sum_seq_lens=2 * 59000, stream_tokens=[t] * 8, all_live_prompts_deep=True)
               for t in range(0, 1201, 15)]
    s = canary.summarize(samples, 8, 4)
    assert s["overall"]["aggregate_tok_s"] == 10
    assert s["overall"]["per_mean_resident_tok_s"] == 5
    assert s["overall"]["projected_tok_s_at_budget"] == 20
    assert s["overall"]["per_offered_stream_tok_s"] == [1] * 8
    assert len(s["five_minute_windows"]) == 4
    samples[40]["tokens"] = 0  # even a reset that later recovers is rejected
    with pytest.raises(ValueError):
        canary.summarize(samples, 8, 4)


def test_owned_pid_identity_guard_and_teardown():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        start = canary.identity(child.pid)
        canary.stop_group(child.pid, "invalid-start-time")
        assert child.poll() is None
        canary.stop_group(child.pid, start)
        child.wait(timeout=4)
        assert child.returncode != 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_notebook_all_code_inline_and_placeholder_before_install(tmp_path):
    builder.build(output_dir=tmp_path / "notebooks")
    p = tmp_path / "notebooks" / (builder.SLUG + ".ipynb")
    nb = json.loads(p.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile(c, "notebook.py", "exec")
    parsed = ast.parse(code[0])
    sources = ast.literal_eval(next(n.value for n in parsed.body if isinstance(n, ast.Assign)
                                  and any(isinstance(x, ast.Name) and x.id == "SOURCES" for x in n.targets)))
    for name, text in sources.items():
        assert text == (ROOT / "scripts" / name).read_text()
    inp = tmp_path / "input"
    inp.mkdir()
    tasks = {"visible": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}, {"input": [[4]]}]}}
    for name in ("arc-agi_training_challenges.json", "arc-agi_test_challenges.json"):
        (inp / name).write_text(json.dumps(tasks))
    work = tmp_path / "working"
    work.mkdir()
    prefix = code[0].split("SOURCES = ", 1)[0].replace("/kaggle/input/arc-prize-2026-arc-agi-2", str(inp)).replace("/kaggle/working", str(work))
    prefix = prefix.replace(builder.VISIBLE_SHA, hashlib.sha256((inp / "arc-agi_test_challenges.json").read_bytes()).hexdigest())
    # Only the dependency-free placeholder prefix executes; no GPU/subprocess call.
    exec(compile(prefix, "placeholder.py", "exec"), {})
    result = json.loads((work / "submission.json").read_text())
    assert len(result["visible"]) == 2
    assert set(result["visible"][0]) == {"attempt_1", "attempt_2"}
    meta = json.loads(p.with_suffix(".kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaL4" and meta["enable_internet"] is False and meta["is_private"] is True
    assert meta["kernel_sources"] == [] and len(meta["dataset_sources"]) == 1
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"


def test_nvidia_budget_payload_and_residency_from_json_only():
    import c24_flashnext_budget as b
    root = Path("/tmp/c24-source-audit-20261016/nvidia")
    if not root.exists() or not b.HEADER_DIR.exists():
        pytest.skip("CPU source/header fixtures absent")
    d = b.calculate(json.loads((root / "config.json").read_text()),
                    json.loads((root / "model.safetensors.index.json").read_text()))
    assert d["precision_ledger"]["matrices"] == 384
    assert d["ideal_compact_mxfp8_savings_bytes_per_rank"] == 733524480
    assert d["nvidia_tensor_name_suffix_counts"]["nvfp4_csf_fixed"] == 48 * 512 * 3
    for row in d["rows"]:
        pool = row["cache_and_state_pool_gib"] * 2**30
        unit = 59008 * row["bytes_per_token_per_rank"] + 32 * 2**20
        n = row["resident_59k"]
        assert n * unit <= pool + .01 and (n + 1) * unit > pool
        assert row["measured"] is False
    rows = {(r["pruned_percent"], r["variant"]): r for r in d["rows"]}
    assert rows[(12.5, "RadixArk / SGLang FP8 KV")]["resident_59k"] == 4
    assert rows[(25, "RadixArk / SGLang FP8 KV")]["resident_59k"] == 9


def test_checkpoint_view_changes_config_and_preserves_source(tmp_path):
    source = Path("/media/jcole75/8T/arc2026-data/kaggle-kernel-sources/c15_20261013/models/flash-next-base/config.json")
    if not source.exists():
        pytest.skip("frozen config fixture absent")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_bytes(source.read_bytes())
    # No tensor data: a tiny text shard stands in for an indexed file.
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"unused": "fixture.safetensors"}}))
    (base / "fixture.safetensors").write_text("CPU fixture, no tensors")
    out = tmp_path / "view"
    receipt = prune.checkpoint_view(base, out, plan())
    assert json.loads((base / "config.json").read_text())["text_config"]["num_experts"] == 512
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["text_config"]["num_experts"] == 448 and cfg["language_model_only"] is True
    assert (out / "fixture.safetensors").is_symlink() and receipt["mtp_steps"] == 0
