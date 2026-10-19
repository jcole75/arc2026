from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_nvarc_primary_fill_audit_20260922 import artifact, embedded_modules, load, run_group, sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import create_nvarc93k_primary_fill_recovery_20260923 as builder


@pytest.fixture(scope="module")
def old():
    # This builder's cell sources match the API-pulled submitted version 4.
    return embedded_modules(builder.previous.build_notebook())


@pytest.fixture(scope="module")
def fixed():
    return embedded_modules(builder.build_notebook())


def scheduler(modules, root, monkeypatch, *, fail_primary=False, consume_budget=False):
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(root)
    challenge_path = root / "challenges.json"
    tasks = {
        "covered": {"train": [], "test": [{"input": [[1]]}]},
        "partial": {"train": [], "test": [{"input": [[1]]}] * 3},
        "empty": {"train": [], "test": [{"input": [[1]]}]},
    }
    challenge_path.write_text(json.dumps(tasks))
    outputs = root / "outputs"
    artifact(outputs / "lr5e5", "covered_0.identity", [sample(9)])
    artifact(outputs / "lr5e5", "partial_0.identity", [sample(3)])
    artifact(outputs / "lr5e5", "partial_1.identity.tmp.12", [sample(4)])
    artifact(outputs / "lr5e5", "empty_0.identity", [])
    decoder = load(modules["arc_decoder.py"])
    monkeypatch.setitem(sys.modules, "arc_decoder", SimpleNamespace(ArcDecoder=decoder["ArcDecoder"]))
    events = []
    clock = SimpleNamespace(now=100)
    class Queue:
        def __init__(self): self.items = []
        def put(self, item): self.items.append(item)
    def spawn(_worker, args, **kwargs):
        events.append({"arm": args[2], "keys": [x for x in args[0].items if x],
                       "rows": args[4] if len(args) > 4 else None})
        if args[2] == "lr5e5":
            if consume_budget:
                clock.now = 950
            if fail_primary:
                raise RuntimeError("injected worker crash after partial output")
    manager = SimpleNamespace(Queue=Queue, shutdown=lambda: None)
    cfg = SimpleNamespace(apply_runtime_environment=lambda: None, OUTPUT_DIR=str(outputs),
                          TTT_GROUP_SIZE=1, INFERENCE_GROUP_SIZE=1, NUM_GPUS=4,
                          MIN_SECONDS_TO_START_GROUP=120, augmentation_summary=lambda: "",
                          challenges_path=lambda: str(challenge_path))
    ns = load(modules["starter.py"], {"main", "chunked", "eligibility_rows", "predicted_rows", "write_phase_receipt", "public_probe_plan", "save_public_primary_snapshot"},
              CFG=cfg, mp=SimpleNamespace(Manager=lambda: manager, spawn=spawn),
              time=SimpleNamespace(time=lambda: clock.now))
    ns.update(keys_to_run=lambda: list(tasks), clear_worker_flags=lambda _: None, local_worker=object())
    return ns, events


def test_submitted_primary_worker_crash_prevents_lower_lr(old, tmp_path, monkeypatch):
    ns, events = scheduler(old, tmp_path, monkeypatch, fail_primary=True)
    with pytest.raises(RuntimeError, match="injected worker crash"):
        ns["main"](1000)
    assert [e["arm"] for e in events] == ["lr5e5"]


def test_recovery_starts_after_primary_crash_and_preserves_row_indices(fixed, tmp_path, monkeypatch):
    ns, events = scheduler(fixed, tmp_path, monkeypatch, fail_primary=True)
    ns["main"](1000)
    assert [e["arm"] for e in events] == ["lr5e5", "lr2e5"]
    assert events[1]["keys"] == [("partial",), ("empty",)]
    assert events[1]["rows"] == ["partial_1", "partial_2", "empty_0"]
    receipt = json.loads((tmp_path / "dual_lr_phase_receipt.json").read_text())
    assert receipt["phases"][0]["status"] == "worker_failure"
    assert receipt["phases"][1]["status"] == "workers_returned"
    assert receipt["after_primary"]["missing_outputs"] == 3
    assert receipt["after_primary"]["missing_rows_by_task"]["covered"] == []


def test_budget_exhaustion_is_recorded_without_spawning_fill(fixed, tmp_path, monkeypatch):
    ns, events = scheduler(fixed, tmp_path, monkeypatch, consume_budget=True)
    ns["main"](1000)
    assert len(events) == 1
    receipt = json.loads((tmp_path / "dual_lr_phase_receipt.json").read_text())
    assert receipt["phases"][1]["status"] == "skipped_budget"
    assert receipt["after_primary"]["missing_outputs"] == 3


@pytest.mark.parametrize("which", ["old", "fixed"])
def test_any_real_grid_excludes_a_row_regardless_of_quality(which, request, tmp_path, monkeypatch):
    modules = request.getfixturevalue(which)
    ns, events = scheduler(modules, tmp_path, monkeypatch)
    ns["main"](1000)
    assert ("covered",) not in events[1]["keys"]
    # Even one decoded prediction is coverage. No labels or completion receipts
    # are involved, so this also models early timeout with one valid prediction.
    assert ("partial",) in events[1]["keys"]


def test_all_covered_skips_fill_with_time_left(fixed, tmp_path, monkeypatch):
    ns, events = scheduler(fixed, tmp_path, monkeypatch)
    for row in ("partial_1", "partial_2", "empty_0"):
        artifact(tmp_path / "outputs" / "lr5e5", row + ".identity", [sample(1)])
    ns["main"](1000)
    assert len(events) == 1
    receipt = json.loads((tmp_path / "dual_lr_phase_receipt.json").read_text())
    assert receipt["phases"][1]["status"] == "skipped_no_missing_predictions"
    assert receipt["seconds_unused"] == 900


def test_fill_inference_skips_covered_rows_and_keeps_training_pairs(fixed):
    loader = load(fixed["arc_loader.py"], {"ArcDataset"})
    task = {"train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[i]]} for i in range(3)]}
    ds = loader["ArcDataset"](queries={"task": task}, is_orig=True)
    cfg = SimpleNamespace(INFERENCE_TARGET_BASE_KEYS={"task_1", "task_2"})
    fn = load(fixed["arc_solver.py"], {"inference_rows"}, CFG=cfg)["inference_rows"]
    selected = fn(ds)
    assert selected.keys == ["task_1", "task_2"]
    assert selected.queries["task_1"]["test"] == [{"input": [[1]]}]
    assert selected.queries["task_1"]["train"] == task["train"]
    cfg.INFERENCE_TARGET_BASE_KEYS = None
    assert fn(ds).keys == ["task_0", "task_1", "task_2"]


def coordinator(modules, root, monkeypatch, hidden):
    monkeypatch.chdir(root)
    def merge():
        (root / "submission.json").write_text('{"task": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}')
    monkeypatch.setitem(sys.modules, "make_submission", SimpleNamespace(main=merge))
    process = SimpleNamespace(poll=lambda: 1, wait=lambda: 1)
    cfg = SimpleNamespace(apply_runtime_environment=lambda: None, compute_end_time=lambda: 1000,
                          augmentation_summary=lambda: "", OUTPUT_DIR=str(root / "outputs"),
                          is_rerun=lambda: hidden)
    ns = load(modules["run_all.py"], {"main"}, CFG=cfg, sys=sys,
              time=SimpleNamespace(time=lambda: 100, sleep=lambda _: None),
              subprocess=SimpleNamespace(Popen=lambda *_a, **_k: process,
                                         run=lambda *_a, **_k: SimpleNamespace(returncode=0)),
              maybe_uninstall_tensorflow=lambda: None)
    return ns["main"]()


def test_submitted_coordinator_swallows_nonzero_starter_exit(old, tmp_path, monkeypatch):
    assert coordinator(old, tmp_path, monkeypatch, False) is None
    assert (tmp_path / "submission.json").exists()
    assert not (tmp_path / "dual_lr_runtime_receipt.json").exists()


@pytest.mark.parametrize("hidden", [False, True])
def test_worker_failure_is_visible_and_hidden_partial_answers_survive(fixed, tmp_path, monkeypatch, hidden):
    assert coordinator(fixed, tmp_path, monkeypatch, hidden) == (0 if hidden else 1)
    receipt = json.loads((tmp_path / "dual_lr_runtime_receipt.json").read_text())
    assert receipt["status"] == "degraded" and receipt["starter_exit_code"] == 1
    assert receipt["errors"]
    assert json.loads((tmp_path / "submission.json").read_text())["task"][0]["attempt_1"] == [[1]]


def test_primary_candidates_still_win_when_both_lrs_exist(fixed):
    ns = load(fixed["make_submission.py"], {"valid_grid", "grid_key", "merge_row"})
    high = {"attempt_1": [[1]], "attempt_2": [[2]]}
    low = {"attempt_1": [[7]], "attempt_2": [[8]]}
    fallback = {"attempt_1": [[0]], "attempt_2": [[0]]}
    assert ns["merge_row"](low, high, fallback, True) == high
    assert ns["merge_row"](low, fallback, fallback, False) == low


def test_target_rows_reach_the_spawned_worker(fixed, tmp_path, monkeypatch):
    calls = []
    cfg = SimpleNamespace(apply_runtime_environment=lambda: None, OUTPUT_DIR=str(tmp_path))
    for name in ("triton", "torchvision", "bitsandbytes"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(set_device=lambda _: None), set_default_device=lambda _: None))
    monkeypatch.setitem(sys.modules, "arc_solver", SimpleNamespace(worker=lambda *args: calls.append(
        (args, cfg.INFERENCE_TARGET_BASE_KEYS, cfg.OUTPUT_DIR))))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("NVARC_DUAL_LR", "")
    ns = load(fixed["starter.py"], {"local_worker"}, CFG=cfg)
    ns["open"] = lambda path, mode: (tmp_path / Path(path).name).open(mode)
    queue = object()
    ns["local_worker"](0, queue, 1000, "lr2e5", "2e-5", ["task_1", "task_2"])
    assert calls == [((0, queue, 1000), frozenset({"task_1", "task_2"}), str(tmp_path / "lr2e5"))]


def test_repaired_process_group_retains_candidate_and_deadline_guards(fixed, tmp_path):
    deadlines = run_group(fixed["arc_solver.py"], tmp_path)
    assert deadlines and all(value == 1420 for _, value in deadlines)
    assert (tmp_path / "task_0.identity").is_file()
