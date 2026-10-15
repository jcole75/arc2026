"""CPU-only calibration, mask identity and preemption contracts for C23b."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c23_flashnext_prune as prune
import c23_flashnext_routing as routing
import c23_gh200_guard as guard
import c23_flashnext_capture_driver as driver


@pytest.fixture
def snapshot():
    # A valid 512-token population, with one tied-mass pair distinguished by
    # count. Holding it out gives an independently testable discarded-mass sum.
    mass = [1.] * 512
    counts = [10] * 512
    counts[0], counts[1] = 11, 9
    result = dict(format=routing.FORMAT, splits={})
    for split in ("usage", "heldout"):
        result["splits"][split] = {str(i): dict(tokens=512, mass=mass[:], counts=counts[:]) for i in range(48)}
    return result


def test_panel_is_deterministic_disjoint_and_strips_test_outputs():
    training = {f"t{i}": dict(train=[dict(input=[[1]], output=[[2]])],
                             test=[dict(input=[[3]], output=[[4]])]) for i in range(70)}
    challenges, targets = routing.make_panel(training)
    other, other_targets = routing.make_panel(dict(reversed(list(training.items()))))
    assert challenges == other and targets == other_targets
    usage, held = ({t for t, _ in targets[s]} for s in ("usage", "heldout"))
    assert len(usage) == 48 and len(held) == 12 and not usage & held
    assert all(set(task["test"][0]) == {"input"} for task in challenges.values())
    assert all(task["train"][0]["output"] == [[2]] for task in challenges.values())


def test_top10_mass_matches_full_softmax_and_ignores_shared_logit():
    import torch

    logits = torch.randn(9, 513, generator=torch.Generator().manual_seed(73))
    logits[:, 512] = 100000
    got, ids = routing.selected_weights(logits)
    full = logits[:, :512].float().softmax(-1)
    selected = full.gather(-1, ids)
    torch.testing.assert_close(got, selected / selected.sum(-1, keepdim=True))
    assert ids.max() < 512
    torch.testing.assert_close(got.sum(-1), torch.ones(9))


def test_prefill_decode_accumulation_and_split_separation(tmp_path):
    import torch

    collector = routing.Collector(tmp_path, start_thread=False)
    routing.atomic_json(tmp_path / "control.json", dict(split="usage"))
    logits = torch.arange(512).float().repeat(7, 1)
    # Seven prefill rows plus one generated-token row, every target layer.
    for rows in (logits, logits[:1]):
        for layer in range(48):
            collector.add(layer, *routing.selected_weights(rows))
    collector.snapshot()
    first = json.loads((tmp_path / f"routing_{__import__('os').getpid()}.json").read_text())
    for s in first["splits"]["usage"].values():
        assert s["tokens"] == 8 and sum(s["counts"]) == 80
        assert s["max_batch_rows"] == 7 and s["min_batch_rows"] == 1
        assert sum(s["mass"]) == pytest.approx(8)
    routing.atomic_json(tmp_path / "control.json", dict(split="heldout"))
    for layer in range(48):
        collector.add(layer, *routing.selected_weights(logits[:2]))
    collector.snapshot()
    final = json.loads((tmp_path / f"routing_{__import__('os').getpid()}.json").read_text())
    routing.validate_snapshot(final)
    assert final["splits"]["heldout"]["0"]["tokens"] == 2
    assert final["splits"]["usage"]["0"]["tokens"] == 8


def test_capture_excludes_warmup_padding_and_graph_replay():
    import torch

    logits = torch.zeros(5, 512)
    context = SimpleNamespace(attn_metadata=None, cudagraph_runtime_mode="NONE", is_padding=None)
    assert routing.real_logits(logits, context) is None
    context.attn_metadata = {"qsa": SimpleNamespace(num_actual_tokens=3)}
    assert routing.real_logits(logits, context).shape[0] == 3
    context.is_padding = torch.tensor([False, True, False, True, True])
    assert routing.real_logits(logits, context).shape[0] == 2
    context.cudagraph_runtime_mode = "FULL"
    with pytest.raises(RuntimeError, match="eager"):
        routing.real_logits(logits, context)


def test_source_patch_is_pinned_and_after_both_gate_paths(monkeypatch):
    source = b'''class MoERunner:
    def _forward_impl(self, router_logits):
        if self.gate:
            if self._fse_fuse_gate:
                router_logits = combined_gate()
            else:
                router_logits, _ = self.gate()
        with self._sequence_parallel_context():
            return self._apply_quant_method(router_logits)
    def _apply_quant_method(self, router_logits):
        if self.routed_experts.quant_method.is_monolithic:
            fused_out = self.routed_experts.forward_monolithic()
        else:
            topk_weights, topk_ids = self.router.select_experts(router_logits)
            fused_out = self.routed_experts.forward_modular(
                topk_weights=topk_weights, topk_ids=topk_ids)
        return fused_out
'''
    with pytest.raises(RuntimeError, match="unrecognized"):
        routing.patch_capture(source)
    monkeypatch.setattr(routing, "GH200_RUNNER_SHA256", hashlib.sha256(source).hexdigest())
    patched = routing.patch_capture(source)
    assert patched.index("capture_runner_routes(self") > patched.index("self.router.select_experts")
    assert patched.index("capture_runner_routes(self") < patched.index("self.routed_experts.forward_modular")


@pytest.mark.parametrize("tag,dropped", [("25", 128), ("375", 192), ("50", 256)])
def test_mass_count_order_nested_masks_and_heldout_metric(snapshot, tmp_path, tag, dropped):
    # The tied-mass ranking prefers expert 1 (count 9) over expert 0 (11).
    masks = routing.derive_masks(snapshot, dict(run="synthetic-cpu-test"))
    assert set(masks["25"]["pruned"]["0"]) <= set(masks["375"]["pruned"]["0"]) <= set(masks["50"]["pruned"]["0"])
    mask = masks[tag]
    assert 1 in mask["pruned"]["0"] and 0 not in mask["pruned"]["0"]
    assert mask["pruned_per_layer"] == dropped
    assert mask["heldout_routing_on_pruned"]["weight_mean"] == pytest.approx(dropped / 512)
    path = tmp_path / "mask.json"
    routing.atomic_json(path, mask)
    plan = prune.load_plan(path, routing.sha(path))
    assert plan["kept_count"] == 512 - dropped
    # Exercise the actual physical loader remapping for ALL deep masks.
    stream = []
    for layer in range(48):
        base = f"model.language_model.layers.{layer}.mlp."
        stream.append((base + "gate.weight", np.arange(512).reshape(512, 1)))
        stream.append((base + f'experts.{plan["kept"][layer][0]}.up_proj.weight', (layer, "first")))
    result = dict(prune.filter_weights(stream, plan))
    assert result["model.language_model.layers.0.mlp.gate.weight"].shape == (512 - dropped, 1)
    assert result["model.language_model.layers.0.mlp.experts.0.up_proj.weight"] == (0, "first")


def test_heldout_cannot_influence_ranking(snapshot):
    original = routing.derive_masks(snapshot, {})
    changed = copy.deepcopy(snapshot)
    for s in changed["splits"]["heldout"].values():
        s["mass"][0], s["mass"][511] = 0., 2.
    other = routing.derive_masks(changed, {})
    assert all(original[tag]["pruned"] == other[tag]["pruned"] for tag in original)


@pytest.mark.parametrize("mutation", ["missing_layer", "partial_pass", "nan", "count", "mass"])
def test_corrupt_capture_never_derives_masks(snapshot, mutation):
    layers = snapshot["splits"]["usage"]
    if mutation == "missing_layer":
        layers.pop("47")
    elif mutation == "partial_pass":
        layers["0"]["tokens"] += 1
    elif mutation == "nan":
        layers["0"]["mass"][0] = float("nan")
    elif mutation == "count":
        layers["0"]["counts"][0] += 1
    else:
        layers["0"]["mass"][0] += 1
    with pytest.raises(ValueError):
        routing.derive_masks(snapshot, {})


@pytest.mark.parametrize("tag,kept", [("25", 384), ("375", 320), ("50", 256)])
def test_missing_or_tampered_ready_receipt_is_rejected(snapshot, tmp_path, tag, kept):
    masks = tmp_path / "masks"
    masks.mkdir()
    with pytest.raises(FileNotFoundError):
        routing.validate_ready(masks, tag)
    routing.atomic_json(tmp_path / "panel.json", {})
    routing.atomic_json(tmp_path / "routing_final.json", snapshot)
    provenance = dict(panel_sha256=routing.sha(tmp_path / "panel.json"),
                      snapshot_sha256=routing.sha(tmp_path / "routing_final.json"))
    mask = routing.derive_masks(snapshot, provenance)[tag]
    path = masks / f"prune{tag}.json"
    routing.atomic_json(path, mask)
    routing.atomic_json(masks / "READY.json", dict(format="arc-routing-masks-ready-v1", training_only=True,
                        provenance=provenance, masks={tag: dict(sha256=routing.sha(path))}))
    assert routing.validate_ready(masks, tag)[1]["kept_count"] == kept
    with path.open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="SHA256"):
        routing.validate_ready(masks, tag)


def test_runtime_mask_cannot_disable_hash_validation(monkeypatch):
    monkeypatch.setattr(prune, "_PLAN", None)
    monkeypatch.setenv("C23_PRUNE_SHA256", "")
    with pytest.raises(ValueError, match="nonempty"):
        prune.runtime_plan()


@pytest.mark.parametrize("problem,expected", [
    (None, "CPU preflight passed: prune25"),
    ("missing_finish", "q33a has no terminal receipt"),
    ("failed_capture", "q33a did not finish successfully"),
    ("unreleased_container", "q33a did not finish successfully"),
    ("wrong_fraction", "wrong deep-prune fraction"),
    ("mask_tamper", "SHA256 mismatch"),
    ("empty_digest", "missing mask SHA256"),
    ("stage_tamper", "staged source/input changed"),
    ("stale_capture", "different staged implementation"),
])
def test_prune25_cpu_preflight_checks_capture_and_mask_before_gpu(
        snapshot, tmp_path, monkeypatch, problem, expected):
    # Run the actual shell preflight with synthetic CPU artifacts. Redirect all
    # operational paths and trap GPU/lock commands so a regression cannot use them.
    stage, direct, model, runs, fakebin = (tmp_path / n for n in
                                         ("stage", "direct", "checkpoint", "runs", "bin"))
    capture = runs / "flashnext_routing_capture_c23b_20261015"
    masks = capture / "masks"
    for p in (stage, direct, model, masks, fakebin):
        p.mkdir(parents=True)
    launcher = (ROOT / "scripts/memhole/gh200_queue/c23_flashnext_job.sh").read_text()
    replacements = {
        "/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c": str(model),
        "D=/home/ubuntu/arc2026-staged/direct_gh200_20261002": f"D={direct}",
        "S=/home/ubuntu/arc2026-staged/memhole/c23b_20261015": f"S={stage}",
        "SCHED=/home/ubuntu/GH200_SCHEDULE.md": f"SCHED={tmp_path / 'schedule'}",
        "A=/lambda/nfs/east-3/arc2026-drm": f"A={tmp_path}",
        "/home/ubuntu/gh200_gpu.lock": str(tmp_path / "gpu.lock"),
    }
    for old, new in replacements.items():
        assert old in launcher
        launcher = launcher.replace(old, new)
    (stage / "c23_flashnext_job.sh").write_text(launcher)
    for name in ("c23_flashnext_prune.py", "c23_flashnext_routing.py"):
        (stage / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    routing.atomic_json(stage / "allowed_checkpoint.json", dict(
        path=str(model), read_only=True, user_authorized_arc3_read_only=True))
    routing.atomic_json(model / "config.json", dict(text_config=dict(
        num_experts=512, num_hidden_layers=48, num_experts_per_tok=10)))
    for name in ("direct_arm.py", "arcprize_system_prompt.txt", "eval120_challenges.json"):
        (direct / name).write_text("synthetic CPU fixture\n")
    routing.atomic_json(direct / "dev40_targets_20261013.json", [[f"t{i}", 0] for i in range(40)])
    routing.atomic_json(stage / "stage_manifest.json", dict(
        files={p.name: routing.sha(p) for p in stage.iterdir()},
        checkpoint_config_sha256=routing.sha(model / "config.json"),
        direct_inputs={p.name: routing.sha(p) for p in direct.iterdir()}))
    routing.atomic_json(capture / "panel.json", {})
    routing.atomic_json(capture / "routing_final.json", snapshot)
    provenance = dict(panel_sha256=routing.sha(capture / "panel.json"),
                      snapshot_sha256=routing.sha(capture / "routing_final.json"),
                      stage_manifest_sha256=("0" * 64 if problem == "stale_capture" else
                                             routing.sha(stage / "stage_manifest.json")))
    mask = routing.derive_masks(snapshot, provenance)["50" if problem == "wrong_fraction" else "25"]
    routing.atomic_json(masks / "prune25.json", mask)
    routing.atomic_json(masks / "READY.json", dict(
        format="arc-routing-masks-ready-v1", training_only=True, provenance=provenance,
        masks={"25": dict(sha256="" if problem == "empty_digest" else routing.sha(masks / "prune25.json"))}))
    if problem != "missing_finish":
        routing.atomic_json(capture / "FINISH.json", dict(
            returncode=int(problem == "failed_capture"), container_released=problem != "unreleased_container"))
    if problem == "mask_tamper":
        with (masks / "prune25.json").open("a") as f:
            f.write(" ")
    if problem == "stage_tamper":
        with (stage / "c23_flashnext_prune.py").open("a") as f:
            f.write("\n# changed\n")
    for name in ("flock", "nvidia-smi", "sudo"):
        p = fakebin / name
        p.write_text(f"#!/bin/bash\nprintf 'unexpected GPU/lock command\\n' >> '{tmp_path / 'gpu_called'}'\nexit 99\n")
        p.chmod(0o755)
    monkeypatch.setenv("PATH", str(fakebin) + ":" + os.environ["PATH"])
    result = subprocess.run(["bash", str(stage / "c23_flashnext_job.sh"), "prune25", "--preflight-only"],
                            capture_output=True, text=True, timeout=15)
    assert (result.returncode == 0) == (problem is None), result.stdout + result.stderr
    assert expected in result.stdout + result.stderr
    assert not (tmp_path / "gpu_called").exists()
    assert not (tmp_path / "gpu.lock").exists() and not (tmp_path / "schedule").exists()


def test_queued_jobs_use_shared_guarded_entrypoint_and_expected_modes():
    base = ROOT / "scripts/memhole/gh200_queue"
    for name, mode in [("q33a_flashnext_routing_capture.sh", "capture"),
                       ("q33b0_flashnext_pruned25_dev40.sh", "prune25"),
                       ("q33b_flashnext_pruned_dev40.sh", "prune50"),
                       ("q33c_flashnext_pruned375_dev40.sh", "prune375")]:
        assert "c23_flashnext_job.sh " + mode in (base / name).read_text()
    text = (base / "c23_flashnext_job.sh").read_text()
    assert text.index("preflight\nexec 9>") < text.index("docker run")
    assert "flock -n 9" in text and "HARD=$(( START + WALL - 180 ))" in text
    assert "WALL=4500" in text and "WALL=12600" in text
    assert "--gpus all" in text and "--pull never" in text
    assert '"$MODEL:/models/base:ro"' in text
    assert "--max-tokens 102400" in text and "--concurrency 6" in text
    assert "--seed-base 20261013" in text


def test_future_free_note_does_not_release_a_live_claim():
    assert guard.latest_claim("ARC-3: CLAIMS GPU\nARC-3: note starts when GPU free\n")[0]
    assert guard.latest_claim("ARC-3: CLAIMS GPU\nARC-3: FINISH phase; more phases follow\n")[0]
    assert guard.latest_claim("ARC-3: CLAIMS GPU (confirmation pairs)\nARC-3: FINISH A/B/C phase; GPU free\nARC-3: START next phase\n")[0]
    assert not guard.latest_claim("ARC-3: CLAIMS GPU\nARC-3: FINISH all work; GPU free for ARC-2\n")[0]


def test_hook_uses_native_selected_ids_and_excludes_draft_layers(tmp_path, monkeypatch):
    import torch

    collector = routing.Collector(tmp_path, start_thread=False)
    routing.atomic_json(tmp_path / "control.json", dict(split="usage"))
    monkeypatch.setattr(routing, "_COLLECTOR", collector)
    context = SimpleNamespace(attn_metadata={"qsa": SimpleNamespace(num_actual_tokens=2)},
                              cudagraph_runtime_mode="NONE", is_padding=None)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(get_forward_context=lambda: context))
    runner = SimpleNamespace(layer_name="language_model.model.layers.0.mlp.experts",
                             router=SimpleNamespace(top_k=10, renormalize=True, scoring_func="softmax"))
    # Native tie decisions are authoritative. There are no logits to re-rank.
    ids = torch.arange(100, 110).repeat(3, 1)
    weights = torch.full((3, 10), .1)
    routing.capture_runner_routes(runner, weights, ids)
    assert collector.stats[("usage", 0)]["counts"][100:110].tolist() == [2] * 10
    assert collector.stats[("usage", 0)]["tokens"] == 2
    runner.layer_name = "mtp.layers.0.mlp.experts"
    routing.capture_runner_routes(runner, weights, ids)
    assert collector.stats[("usage", 0)]["tokens"] == 2


@pytest.mark.parametrize("incomplete_holdout", [False, True])
def test_capture_driver_publication_and_incomplete_split_failure(snapshot, tmp_path, monkeypatch, incomplete_holdout):
    stage, direct, out = (tmp_path / n for n in ("stage", "direct", "out"))
    for p in (stage, direct, out, out / "routing"):
        p.mkdir()
    training = {f"t{i}": dict(train=[dict(input=[[1]], output=[[2]])], test=[dict(input=[[3]])]) for i in range(70)}
    challenges, targets = routing.make_panel(training)
    routing.atomic_json(stage / "training60_challenges.json", challenges)
    for split in targets:
        routing.atomic_json(stage / f"{split}_targets.json", targets[split])
    routing.atomic_json(stage / "panel.json", dict(training_only=True, splits=targets,
                        challenge_sha256=routing.sha(stage / "training60_challenges.json")))
    routing.atomic_json(stage / "stage_manifest.json", {})
    snapshot.update(updated_unix=time.time() + 100, population="synthetic CPU fixture")
    routing.atomic_json(out / "routing/routing_123.json", snapshot)
    seen = []

    def fake_run(command, **kwargs):
        phase_out = Path(command[command.index("--out") + 1])
        seen.append(phase_out.name)
        selected = targets[phase_out.name]
        if incomplete_holdout:
            selected = selected[:6]
        records = [dict(task=t, test_index=j, attempt=1, parsed=False,
                        usage=dict(prompt_tokens=123, completion_tokens=456)) for t, j in selected]
        (phase_out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        assert command[command.index("--max-tokens") + 1] == "24576"
        assert command[command.index("--concurrency") + 1] == "6"
        assert "training60_challenges.json" in command[command.index("--challenges") + 1]
        if incomplete_holdout:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["driver", "--stage", str(stage), "--direct", str(direct),
                        "--out", str(out), "--port", "12345", "--deadline", str(time.time() + 3000)])
    if incomplete_holdout:
        with pytest.raises(RuntimeError, match="refusing to mix"):
            driver.main()
        assert seen == ["heldout"] and not (out / "masks/READY.json").exists()
    else:
        driver.main()
        assert seen == ["heldout", "usage"]
        assert routing.validate_ready(out / "masks", "50")[1]["kept_count"] == 256
    assert json.loads((out / "routing/control.json").read_text())["split"] == "off"
