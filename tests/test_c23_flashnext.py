"""CPU contracts for a GPU job that has intentionally not been launched."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c23_flashnext_prune as prune
import c23_flashnext_canary as canary
import c23_gh200_guard as guard
import build_flashnext_l4_speed_canary_20261015 as builder
import c23_flashnext_budget as budget


@pytest.fixture
def plan():
    return prune.load_plan(ROOT / "configs/flashnext/prune12_csaky_20260928.json")


def test_mask_identity_and_all_layer_counts(plan):
    assert plan["sha256"] == prune.PRUNE12_SHA256
    assert {len(x) for x in plan["dropped"].values()} == {64}
    assert {len(x) for x in plan["kept"].values()} == {448}
    assert all(set(plan["dropped"][i]).isdisjoint(plan["kept"][i]) for i in range(48))


def test_bad_mask_and_wrong_hash_are_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="SHA256"):
        prune.load_plan(p)
    with pytest.raises(ValueError, match="512-expert"):
        prune.load_plan(p, expected_sha256=None)


def test_physical_stream_preserves_router_expert_alignment(plan):
    weights = []
    for layer in range(48):
        base = f"model.language_model.layers.{layer}.mlp."
        weights.append((base + "gate.weight", np.arange(512 * 2).reshape(512, 2)))
        for expert in range(512):
            weights.append((base + f"experts.{expert}.gate_proj.weight", (layer, expert)))
    weights += [("mtp.layers.0.mlp.experts.0.weight", "draft"), ("model.visual.weight", "vision")]
    got = dict(prune.filter_weights(weights, plan))
    assert len(got) == 48 * (448 + 1) + 2
    for layer in range(48):
        base = f"model.language_model.layers.{layer}.mlp."
        assert got[base + "gate.weight"][:, 0].tolist() == [2 * i for i in plan["kept"][layer]]
        for new, old in enumerate(plan["kept"][layer]):
            assert got[base + f"experts.{new}.gate_proj.weight"] == (layer, old)
    assert got["mtp.layers.0.mlp.experts.0.weight"] == "draft"


def test_partial_stream_and_unknown_names_fail(plan):
    with pytest.raises(RuntimeError, match="incomplete"):
        list(prune.filter_weights([("model.language_model.layers.0.mlp.experts.0.weight", 1)], plan))
    with pytest.raises(RuntimeError, match="unexpected"):
        list(prune.filter_weights([("other.layers.0.mlp.experts.0.weight", 1)], plan))


def test_cpu_logit_mask_equals_physical_router_and_leaves_shared_logit(plan, monkeypatch):
    import torch

    monkeypatch.setattr(prune, "_PLAN", plan)
    runner = torch.nn.Module()
    gate = SimpleNamespace(weight=torch.zeros(512, 4, device="cpu"))
    prune.init_runner_mask(runner, "language_model.model.layers.3.mlp.experts", gate)
    logits = torch.randn(5, 513, generator=torch.Generator().manual_seed(123), device="cpu")
    logits[:, plan["dropped"][3]] = 1000  # removed experts would otherwise win
    masked = logits.index_fill(-1, runner._c23_dropped_experts, float("-inf"))
    keep = plan["kept"][3]
    compact = logits[:, keep]
    assert torch.equal(masked[:, 512], logits[:, 512])
    assert torch.isneginf(masked[:, plan["dropped"][3]]).all()
    torch.testing.assert_close(masked[:, :512].softmax(-1)[:, keep], compact.softmax(-1))
    old_ids = torch.tensor(keep)[compact.topk(10).indices]
    assert torch.equal(masked[:, :512].topk(10).indices, old_ids)
    draft = torch.nn.Module()
    prune.init_runner_mask(draft, "mtp.layers.0.mlp.experts", gate)
    assert draft._c23_dropped_experts is None


def test_physical_config_rejects_mtp_and_pp(plan, monkeypatch):
    monkeypatch.setattr(prune, "_PLAN", plan)
    config = SimpleNamespace(num_hidden_layers=48, num_experts_per_tok=10, num_experts=512)
    v = SimpleNamespace(speculative_config=object(), parallel_config=SimpleNamespace(pipeline_parallel_size=1),
                        model_config=SimpleNamespace(hf_text_config=config))
    with pytest.raises(RuntimeError, match="MTP0"):
        prune.prepare_physical_config(v)
    v.speculative_config = None
    v.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(RuntimeError, match="PP1"):
        prune.prepare_physical_config(v)
    v.parallel_config.pipeline_parallel_size = 1
    prune.prepare_physical_config(v)
    assert config.num_experts == 448 and config.arc_unpruned_num_experts == 512


@pytest.mark.parametrize("release", ["GPU free", "FINISH; GPU free for ARC-2", "RELEASE", "NO CLAIM", "GPU free (done)"])
def test_latest_reservation_event_wins(release):
    text = "ARC-3: CLAIMS GPU\nARC-3: START work\nARC-2: FINISH irrelevant\n"
    assert guard.latest_claim(text)[0]
    assert not guard.latest_claim(text + "ARC-3: " + release + "\nARC-3: note next phase\n")[0]
    assert guard.latest_claim(text + "ARC-3: " + release + "\nARC-3: CLAIMS GPU (new)\n")[0]


def test_unreadable_schedule_is_claimed(tmp_path):
    assert guard.schedule_claimed(tmp_path / "missing")


def test_coverage_does_not_count_errors_or_claim_accuracy():
    targets = [["task", 0], ["task", 1]]
    records = [dict(task="task", test_index=0, attempt=1, parsed=True),
               dict(task="task", test_index=1, attempt=1, error="timeout")]
    assert not guard.coverage(targets, records)["complete"]
    records.append(dict(task="task", test_index=1, attempt=1, parsed=False))
    assert guard.coverage(targets, records)["complete"]
    assert guard.coverage(targets, records)["parsed"] == 1


def test_counter_rates_include_incomplete_requests_and_detect_resets():
    samples = [dict(unix=1000 + t, generation_tokens_total=77 + 400 * t,
                    num_preemptions_total=10 + t // 300, kv_cache_usage_perc=.9,
                    num_requests_running=3, num_requests_waiting=13) for t in range(0, 1501, 5)]
    result = canary.rate_summary(samples)
    assert result["complete"] and result["aggregate_tok_s"] == 400
    assert [x["tok_s"] for x in result["five_minute"]] == [400] * 5
    assert result["preemptions"] == 5 and result["running_mean"] == 3
    samples[-1]["generation_tokens_total"] = 0
    with pytest.raises(ValueError, match="reset"):
        canary.rate_summary(samples)


def test_prometheus_parser_does_not_count_created_or_histogram_as_tokens():
    text = '\n'.join(['vllm:generation_tokens_total{engine="0"} 10',
                      'vllm:generation_tokens_total{engine="1"} 20',
                      'vllm:generation_tokens_created{engine="0"} 12345',
                      'vllm:request_generation_tokens_sum{engine="0"} 999'])
    assert canary.parse_metrics(text)["vllm:generation_tokens_total"] == 30


def test_unknown_source_hash_refuses_patch():
    for mode in ["gh200-logits", "v030-physical"]:
        with pytest.raises(RuntimeError, match="unrecognized"):
            prune.patch_source(b"# not the audited runtime\n", mode)


def test_patches_are_inside_constructor_loader_and_after_both_gate_paths(monkeypatch):
    source = '''class MoERunner:
    def __init__(self, layer_name, gate):
        self.layer_name = layer_name
    def forward(self, hidden_states, router_logits):
        if self.gate is not None:
            if self._fse_fuse_gate:
                router_logits = F.linear(hidden_states, self._combined_gate_weight)
            else:
                router_logits, _ = self.gate(hidden_states)
        with self._sequence_parallel_context():
            return router_logits
'''
    monkeypatch.setattr(prune, "GH200_RUNNER_SHA256", hashlib.sha256(source.encode()).hexdigest())
    patched = prune.patch_source(source, "gh200-logits")
    assert patched.index("index_fill") > patched.index("router_logits, _")
    assert patched.index("index_fill") < patched.index("with self._sequence_parallel_context")
    ast.parse(patched)


def test_notebook_is_inline_offline_bounded_and_has_no_outputs():
    notebook, meta = builder.build()
    assert meta["machine_shape"] == "NvidiaL4" and meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 2 and not meta["kernel_sources"]
    code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    ast.parse(code)
    assert "submission.json" in code and "4500" in code
    assert "arc-agi_training_challenges.json" in code and "solutions.json" not in code
    assert all(not c.get("outputs") for c in notebook["cells"])
    assert notebook["metadata"]["c23"]["source_hashes"]["c23_flashnext_canary.py"] == hashlib.sha256(
        (ROOT / "scripts/c23_flashnext_canary.py").read_bytes()).hexdigest()


def test_cache_budget_includes_replication_indexer_and_state():
    assert budget.MAIN_KV == 12288 and budget.INDEXER == 768
    assert budget.GDN == 14708736
    unpruned, twelve, twentyfive, thirtyseven, fifty = budget.rows()
    assert unpruned["available_cache_gib"] == 0
    assert twelve["resident_at_59k"] == 2
    assert twentyfive["resident_at_59k"] == 5
    assert thirtyseven["resident_at_59k"] == 7
    assert fifty["resident_at_59k"] == 10
    assert fifty["mtp_payload_and_reserve_fit"]
    assert fifty["mtp_resident_at_59k_payload_only"] == 8
    assert twelve["average_context_c8"] > twelve["average_context_c16"]
    assert canary.DEPTH_TOKENS + canary.OUTPUT_CAP <= canary.SERVER_CONTEXT


def test_first_cell_saves_complete_fallback_before_starting_watchdog(tmp_path, monkeypatch):
    """Execute the generated first cell on synthetic files; no subprocess/GPU."""
    notebook, _ = builder.build()
    input_dir = tmp_path / "input/competition"
    input_dir.mkdir(parents=True)
    tasks = {"training-0": {"train": [{"input": [[1]], "output": [[1]]}],
                            "test": [{"input": [[2]]}, {"input": [[3]]}]}}
    (input_dir / "arc-agi_test_challenges.json").write_text(json.dumps(tasks))
    (input_dir / "arc-agi_training_challenges.json").write_text(json.dumps(tasks))
    tree = ast.parse("".join(notebook["cells"][1]["source"]))

    class RemapPaths(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str) and node.value.startswith("/kaggle/"):
                return ast.copy_location(ast.Constant(str(tmp_path / node.value[len('/kaggle/'): ])), node)
            return node

    tree = ast.fix_missing_locations(RemapPaths().visit(tree))
    calls = []
    import subprocess

    def no_process(argv, **kwargs):
        assert (tmp_path / "working/submission.json").is_file()
        calls.append(argv)
        return SimpleNamespace(pid=-1)

    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setenv("TZ", "UTC")
    exec(compile(tree, "c23-first-cell-cpu", "exec"), {})
    result = json.loads((tmp_path / "working/submission.json").read_text())
    assert result == {"training-0": [{"attempt_1": [[0]], "attempt_2": [[0]]}] * 2}
    assert len(calls) == 1 and "watchdog" in calls[0]
    assert (tmp_path / "working/c23/code/c23_flashnext_canary.py").read_text() == (
        ROOT / "scripts/c23_flashnext_canary.py").read_text()
