"""CPU boundary tests for C1e's expensive, irreversible-in-budget gate decisions."""
import copy
import gzip
import json

import pytest

from scripts.opsd.common import file_hash
from scripts.opsd.check_adapter import validate_rank
from scripts.opsd import continue_c1e_h100_20261012 as c1e
from scripts.opsd.half_panel import checkpoint, damage_again
from scripts.opsd.server_worker import server_args


def panel(tmp_path, losses):
    tasks = {str(i): {"test": [{}]} for i in range(172)}
    solutions = {t: [[[1]]] for t in tasks}
    submission = {t: [{"attempt_1": [[1]]}] for t in tasks}
    records = [{"task": t, "test_index": 0, "attempt": 1, "finish": "stop", "parsed": True,
                "usage": {"completion_tokens": 10000}} for t in tasks]
    base = tmp_path / "base"
    base.mkdir()
    (base / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (base / "submission.json").write_text(json.dumps(submission))
    for i in range(losses):
        submission[str(i)][0]["attempt_1"] = [[2]]
    paths = [tmp_path / name for name in ("candidate.json", "challenges.json", "solutions.json")]
    for path, value in zip(paths, (submission, tasks, solutions)):
        path.write_text(json.dumps(value))
    return tasks, records, base, paths


@pytest.mark.parametrize("losses,stop", [(4, False), (5, True), (6, True)])
def test_half_panel_freezes_86_and_stops_at_minus_five(tmp_path, losses, stop):
    _, records, base, paths = panel(tmp_path, losses)
    result = checkpoint(records[:87], *paths[:1], base, *paths[1:], tmp_path / "snapshot", "adapter")
    assert result["records"] == 86 and result["observed_records_at_checkpoint"] == 87
    assert result["paired"]["shared_outputs"] == 86
    assert result["paired"]["paired_new_solves"] == -losses
    assert result["stop_requested"] is stop
    assert len((tmp_path / "snapshot/records.jsonl").read_text().splitlines()) == 86


def test_half_panel_cap_counts_over_cap_exact_grid_as_lost_and_skips_unknown(tmp_path):
    _, records, base, paths = panel(tmp_path, 4)
    records[4]["usage"]["completion_tokens"] = 102401
    records[5]["error"] = "HTTP 400"
    result = checkpoint(records[:86], paths[0], base, paths[1], paths[2], tmp_path / "snapshot", "adapter")
    assert result["paired"]["paired_new_solves"] == -5
    assert result["paired"]["shared_outputs"] == 85 and result["stop_requested"]
    assert result["paired"]["candidate_capped_tokens"] == 84 * 10000 + 102400


def test_half_panel_waits_without_reading_labels_and_retries_midwrite(tmp_path):
    assert checkpoint([{}] * 85, "missing", "missing", "missing", "missing", "missing", "adapter") is None
    broken = tmp_path / "writing.json"
    broken.write_text('{"t":')
    assert checkpoint([{}] * 86, broken, "missing", "missing", "missing", tmp_path / "snapshot", "adapter") is None
    assert not (tmp_path / "snapshot").exists()


def test_partial_damage_does_not_count_missing_as_persistent_or_recovered():
    damage = damage_again([["t", 0], ["u", 0], ["v", 0]],
                          {("t", 0): {"correct": False}, ("u", 0): {"correct": True}})
    assert damage == {"prior_lost_count": 3, "persistent_lost": [["t", 0]],
                      "recovered": [["u", 0]], "unobserved": [["v", 0]]}


def test_nohint_filter_checks_reasoning_only_and_preserves_complete_rows(tmp_path):
    rows, hashes = [], {}
    for i, reasoning in enumerate(("Check the hint.", "Infer the transformation.")):
        rows.append({"task": str(i), "test_index": 0, "attempt": 1, "input_ids": [1, 2], "loss_mask": [0, 1]})
        path = tmp_path / f"{i}_0_a1.json.gz"
        with gzip.open(path, "wt") as out:
            json.dump({"reasoning": reasoning, "messages": [{"content": "hint"}]}, out)
        hashes[path.name] = file_hash(path)
    assert c1e.verify_nohint(rows, rows[1:], tmp_path, hashes) == [["0", 0, 1]]
    changed = copy.deepcopy(rows[1:])
    changed[0]["loss_mask"] = [1, 1]
    with pytest.raises(ValueError, match="whole-row no-hint filter"):
        c1e.verify_nohint(rows, changed, tmp_path, hashes)


def comparison():
    return {"paired": {"shared_outputs": 167, "paired_new_solves": 2,
                       "solve_delta_task_bootstrap_95ci": [-4, 8],
                       "base_tokens_per_solve": 100, "candidate_tokens_per_solve": 110},
            "base_completeness": {"records": 172, "missing": [], "errors_or_unknown_tokens": [1] * 5},
            "candidate_completeness": {"missing": []}}


def test_go_requires_complete_gain_ci_and_1_1_tokens_per_solve():
    c = comparison()
    assert c1e.paired_pass(c) == (True, True)
    for key, value in (("paired_new_solves", 0), ("solve_delta_task_bootstrap_95ci", [-8, 4]),
                       ("candidate_tokens_per_solve", 110.01)):
        changed = copy.deepcopy(c)
        changed["paired"][key] = value
        assert c1e.paired_pass(changed) == (True, False)
    c["candidate_completeness"]["missing"] = [["missing", 0]]
    assert c1e.paired_pass(c) == (False, False)


def test_c1e_rank_only_changes_requested_lora_flag():
    original = server_args(18083, "adapter")
    gentler = server_args(18083, "adapter", max_lora_rank=16)
    index = original.index("--max-lora-rank") + 1
    original[index] = "16"
    assert original == gentler


@pytest.mark.parametrize("rank", [16, 32])
def test_served_check_binds_supported_rank_to_training_config_and_server(rank):
    training = {"rank": rank, "kernel_profile": "torch_segmented"}
    server = {"server_argv": server_args(18083, "adapter", max_lora_rank=rank)}
    validate_rank(training, {"r": rank}, server)
    with pytest.raises(ValueError, match="rank/kernel"):
        validate_rank(training, {"r": 8}, server)
    mismatched = copy.deepcopy(server)
    argv = mismatched["server_argv"]
    argv[argv.index("--max-lora-rank") + 1] = str(48 - rank)
    with pytest.raises(ValueError, match="Server max LoRA rank"):
        validate_rank(training, {"r": rank}, mismatched)


def test_budget_counts_only_c1e_owned_phases(tmp_path, monkeypatch):
    monkeypatch.setattr(c1e, "ROOT", tmp_path)
    for stage, elapsed in (("gate2_retry", 9469), ("gate4", 17732), ("gate2_lowlr", 7000),
                           ("c1e_gate3", 120), ("c1e_gate4", 1000)):
        directory = tmp_path / stage
        directory.mkdir()
        (directory / "guard.json").write_text(json.dumps({"elapsed_seconds": elapsed}))
    assert c1e.Continuation.__new__(c1e.Continuation).gpu_used() == 8120
