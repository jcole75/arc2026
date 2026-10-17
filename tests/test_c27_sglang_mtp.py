"""C27 CPU contracts: independent draft, bounded pool, native acceptance, bundle."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_c24_sglang_notebook as builder
import c24_sglang_canary as canary
import c24_sglang_prune as prune
import c27_sglang_mtp as mtp


@pytest.fixture
def config():
    raw = (ROOT / "configs/flashnext/c27_drafter_config_20261017.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == mtp.CONFIG_SHA
    return json.loads(raw)


def test_only_routed_experts_are_int4_and_draft_is_unpruned(config):
    original = copy.deepcopy(config)
    view = mtp.draft_config(config)
    assert config == original
    assert view["text_config"] == original["text_config"]
    assert view["text_config"]["num_experts"] == 512
    q = view["quantization_config"]
    target = re.compile(q["config_groups"]["mtp_routed_experts"]["targets"][0][3:])
    ignore = re.compile(q["ignore"][0][3:])
    for e in range(512):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"mtp.layers.0.mlp.experts.{e}.{proj}"
            assert target.fullmatch(name) and not ignore.fullmatch(name)
    for name in ("mtp.fc_hidden", "mtp.layers.0.mlp.gate", "mtp.layers.0.mlp.shared_expert.gate_proj",
                 "mtp.layers.0.self_attn.q_proj", "model.shared_head.head"):
        assert not target.fullmatch(name) and ignore.fullmatch(name)
    view["text_config"]["num_experts"] = 384
    with pytest.raises(ValueError, match="geometry"):
        mtp.draft_config(view)


def test_draft_view_pins_metadata_and_links_original_shards(config, tmp_path, monkeypatch):
    base = tmp_path / "public-draft"
    base.mkdir()
    (base / "config.json").write_bytes((ROOT / "configs/flashnext/c27_drafter_config_20261017.json").read_bytes())
    wm = {f"mtp.layers.0.mlp.experts.{e}.{proj}.{suffix}": "mtp-routed-experts-int4.safetensors"
          for e in range(512) for proj in ("gate_proj", "up_proj", "down_proj")
          for suffix in ("weight_packed", "weight_scale", "weight_shape")}
    wm.update({f"synthetic_dense_{i}": "mtp-dense.safetensors" for i in range(31)})
    raw = json.dumps(dict(metadata=dict(total_size=4139535872), weight_map=wm)).encode()
    (base / "model.safetensors.index.json").write_bytes(raw)
    monkeypatch.setattr(mtp, "INDEX_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(mtp, "SHARDS", {name: 8 for name in mtp.SHARDS})
    for name in mtp.SHARDS:
        (base / name).write_bytes(b"fixture!")
    receipt = mtp.checkpoint_view(base, tmp_path / "view")
    assert receipt["experts"] == 512 and receipt["pruned"] is False
    assert receipt["token_map"] is None and receipt["tp"] == receipt["ep"] == 4
    for name in mtp.SHARDS:
        assert (tmp_path / "view" / name).is_symlink()
        assert (tmp_path / "view" / name).resolve() == base / name
    assert json.loads((base / "config.json").read_text()) == config
    (base / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        mtp.checkpoint_view(base, tmp_path / "bad")


@pytest.mark.parametrize("total", [22000 * 2**20, 23659151360])
def test_pool_accounts_for_draft_verify_state_growth_and_headroom(total):
    b = mtp.memory_budget(384, total)
    assert b["mem_fraction_static"] == .90
    assert b["allocation_target_bytes"] == int(total * .90)
    assert b["draft_tensor_bytes"] == 521396384
    assert b["state_bytes_per_slot"] >= 32 * 2**20 + 4 * 14155776
    assert b["growing_bytes_per_token_rank"] == 7488
    assert b["max_total_tokens"] % 64 == 0
    n = b["configured_request_slots"]
    assert 1 <= n <= 6
    assert n * 59008 <= b["max_total_tokens"]
    assert b["resident_by_context"]["91768"] <= b["resident_by_context"]["80000"] <= n
    allocation = (b["target_tensor_bytes"] + b["draft_tensor_bytes"] + b["runtime_reserve_bytes"]
        + b["fixed_verify_padding_bytes"] + n * b["state_bytes_per_slot"]
        + (b["max_total_tokens"] + n * 64) * b["growing_bytes_per_token_rank"])
    assert allocation <= int(total * .90)
    assert total - allocation >= 1_000_000_000
    with pytest.raises(ValueError):
        mtp.memory_budget(384, total, mem_fraction=.97)


def test_runtime_memory_guard_requires_each_of_four_l4s(monkeypatch):
    def query(free, name="NVIDIA L4", count=4):
        monkeypatch.setattr(mtp.subprocess, "run", lambda *a, **kw: SimpleNamespace(
            stdout="\n".join(f"{i}, {name}, {free}" for i in range(count))))
    query(954)  # 1.0 GB floor (10-17)
    assert len(mtp.check_headroom()["gpus"]) == 4
    for free, name, count in ((953, "NVIDIA L4", 4), (2000, "NVIDIA A100", 4), (2000, "NVIDIA L4", 3)):
        query(free, name, count)
        with pytest.raises(ValueError, match="1.0 GB"):
            mtp.check_headroom()


def test_observed_pool_can_shrink_without_becoming_offered_concurrency():
    planned = mtp.memory_budget(384)
    native = dict(version="0.5.21", tp_size=4, ep_size=4, speculative_algorithm="EAGLE",
        speculative_num_steps=3, speculative_eagle_topk=1, speculative_num_draft_tokens=4,
        speculative_token_map=None, speculative_draft_model_quantization="compressed-tensors",
        max_total_num_tokens=250048,
        internal_states=[dict(effective_max_running_requests_per_dp=5)])
    observed = mtp.observed_budget(native, planned)
    assert observed["operational_resident_59k"] == 4
    assert observed["resident_by_context"]["80000"] == 3
    assert observed["native_request_slots"] == 5
    native["speculative_token_map"] = "forbidden-fr-spec-map"
    with pytest.raises(ValueError, match="settings"):
        mtp.observed_budget(native, planned)


def test_launch_defaults_preserved_and_mtp_chain_has_independent_quantization():
    base = canary.server_command("target", 5)
    assert not any(a.startswith("--speculative") for a in base)
    assert base[base.index("--mem-fraction-static") + 1] == "0.90"
    assert "--disable-prefill-cuda-graph" in base
    budget = mtp.memory_budget(384)
    args = canary.server_command("target", 5, 3, "unpruned-draft", budget)
    def value(flag):
        return args[args.index(flag) + 1]
    assert value("--speculative-algorithm") == "NEXTN"
    assert value("--speculative-num-steps") == "3"
    assert value("--speculative-eagle-topk") == "1"
    assert value("--speculative-num-draft-tokens") == "4"
    assert value("--tensor-parallel-size") == value("--expert-parallel-size") == "4"
    assert value("--speculative-draft-model-path") == "unpruned-draft"
    assert value("--speculative-draft-model-quantization") == "compressed-tensors"
    assert value("--speculative-moe-runner-backend") == "auto"
    assert value("--speculative-draft-kv-cache-dtype") == "fp8_e4m3"
    assert "--max-total-tokens" not in args  # 10-17: the server sizes the pool itself (CPU cap was conservative)
    assert "--speculative-token-map" not in args
    for steps in (1, 4):  # 3 and 6 are the supported MTP depths (10-17)
        with pytest.raises(ValueError):
            canary.server_command("target", 5, steps, "draft", budget)


def test_native_acceptance_is_counted_once_across_events_and_recycled_requests():
    stream = dict(verifies=0, correct_drafts=0, proposed_drafts=0)
    def meta(n, correct):
        return dict(spec_verify_ct=n, spec_num_correct_drafts=correct, spec_num_proposed_drafts=3 * n)
    prev = dict.fromkeys(stream, 0)
    mtp.update_acceptance(stream, prev, {})
    for value in (meta(1, 2), meta(1, 2), meta(3, 5)):
        mtp.update_acceptance(stream, prev, value)
    with pytest.raises(ValueError, match="reset"):
        mtp.update_acceptance(stream, prev, meta(1, 2))
    mtp.update_acceptance(stream, dict.fromkeys(stream, 0), meta(2, 1))
    assert stream == dict(verifies=5, correct_drafts=6, proposed_drafts=15)
    rows = [dict(unix=0, running=0, stream_verifies=[0], stream_correct_drafts=[0], stream_proposed_drafts=[0]),
            dict(unix=10, running=1, stream_verifies=[5], stream_correct_drafts=[6], stream_proposed_drafts=[15],
                 spec_accept_length=2.2, spec_accept_rate=.4)]
    summary = mtp.acceptance_summary(rows)
    assert summary["accept_length"] == 2.2 and summary["acceptance_rate"] == .4
    assert summary["verify_forwards"] == 5 and summary["proposed_drafts"] == 15
    with pytest.raises(ValueError, match="reset"):
        mtp.acceptance_summary(list(reversed(rows)))


def test_lazy_speculative_metrics_are_missing_not_zero_and_rank_duplicates_fail():
    raw = 'sglang:realtime_tokens_total{mode="decode"} 100\n'
    assert canary.parse_metrics(raw, 3)["spec_accept_rate"] is None
    raw += 'sglang:spec_accept_length{model_name="one"} 2.5\nsglang:spec_accept_rate{model_name="one"} 0.5\n'
    parsed = canary.parse_metrics(raw, 3)
    assert parsed["spec_accept_length"] == 2.5 and parsed["spec_accept_rate"] == .5
    with pytest.raises(ValueError, match="one DP1"):
        canary.parse_metrics(raw + 'sglang:spec_accept_rate{model_name="two"} .9', 3)


def test_observer_is_source_pinned_and_requires_all_four_unpruned_draft_ranks():
    source = Path("/tmp/c27-sglang-0.5.21/sglang/srt/models/qwen4_exp_mtp.py")
    if not source.exists():
        pytest.skip("stock wheel source fixture absent")
    patched = mtp.patch_mtp_model(source.read_text())
    compile(patched, "mtp-observer.py", "exec")
    assert "super().set_embed_and_head(embed, head)" in patched
    assert "filter_weights" not in patched
    with pytest.raises(ValueError, match="stock"):
        mtp.patch_mtp_model(source.read_text() + "\n")
    rows = [dict(pid=i, tp=4, ep=4, experts=512, local_experts=128, shared_embedding_head=True)
            for i in range(4)]
    raw = "\n".join("C27_DRAFT_SHARED " + json.dumps(r) for r in rows)
    assert len(mtp.draft_receipts(raw)) == 4
    with pytest.raises(ValueError, match="four"):
        mtp.draft_receipts("\n".join(raw.splitlines()[:-1]))
    with pytest.raises(ValueError, match="expert"):
        mtp.draft_receipts(raw.replace('"experts": 512', '"experts": 384', 1))


def test_mtp_builder_self_contained_bundle_leaves_saved_mtp0_unchanged(tmp_path):
    c24 = ROOT / "notebooks" / (builder.SLUG + ".ipynb")
    before = c24.read_bytes()
    result = builder.build(mtp_steps=3, output_dir=tmp_path / "notebooks", bundle_dir=tmp_path / "bundle")
    path = Path(result["notebook"])
    nb = json.loads(path.read_text())
    assert c24.read_bytes() == before
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile("".join(cell["source"]), "c27-cell.py", "exec")
    first, run = ("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    tree = ast.parse(first)
    sources = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SOURCES" for t in n.targets)))
    assert sources["c27_sglang_mtp.py"] == (ROOT / "scripts/c27_sglang_mtp.py").read_text()
    assert sources["c24_sglang_canary.py"] == (ROOT / "scripts/c24_sglang_canary.py").read_text()
    for name, source in sources.items():
        assert source == (ROOT / "scripts" / name).read_text()
        assert hashlib.sha256(source.encode()).hexdigest() == nb["metadata"]["c24_embedded_sha256"][name]
    assert "/kaggle/working/c27" in first and "'--mtp-steps', '3'" in run
    meta = json.loads((tmp_path / "bundle/kernel-metadata.json").read_text())
    assert meta["id"] == "jcole75/" + builder.MTP_SLUG and meta["title"] == builder.MTP_SLUG
    assert meta["docker_image"] == builder.MTP_DOCKER_IMAGE
    assert meta["is_private"] is True and meta["enable_internet"] is False
    assert meta["machine_shape"] == "NvidiaL4" and nb["metadata"]["kaggle"]["accelerator"] == "nvidiaL4"
    assert meta["model_sources"][-1] == mtp.DRAFTER
    assert meta["dataset_sources"] == [builder.WHEELHOUSE]
    assert meta["competition_sources"] == ["arc-prize-2026-arc-agi-2"]
    assert nb["metadata"]["c27_mtp"]["offered"] == [4, 6]
    assert nb["metadata"]["c24_mask_sha256"] == prune.PRUNE25_SHA
    assert (tmp_path / "bundle" / path.name).read_bytes() == path.read_bytes()
    default = builder.build(output_dir=tmp_path / "default")
    original = json.loads(Path(default["notebook"]).read_text())
    assert "c27_mtp" not in original["metadata"]
    assert "c27_sglang_mtp.py" not in original["metadata"]["c24_embedded_sha256"]
