"""C18 host scoring fixtures; synthetic labels never reach a model."""

import copy
import json

import pytest
from scripts import low_union_analyze as scorer
from scripts.direct_arm import GridFrame


def write_json(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def fixture(tmp_path):
    keys = [[f"t{i}", 0] for i in range(4)]
    answers = [[[1, 2, 3], [4, 5, 6]], [[2]], [[0]], [[4]]]
    solutions = {key[0]: [grid] for key, grid in zip(keys, answers, strict=True)}
    challenges = {key[0]: {"train": [], "test": [{"input": [[9]]}]} for key in keys}
    paths = {name: tmp_path / (name + ".json") for name in ("targets", "challenges", "solutions")}
    for name, data in (("targets", keys), ("challenges", challenges), ("solutions", solutions)):
        write_json(paths[name], data)

    def run(name, correct, *, repaired=(), frame=None, missing=()):
        path = tmp_path / name
        path.mkdir()
        frame = frame or GridFrame()
        rows, sub = [], {}
        for i, (task, index) in enumerate(keys):
            if i in missing:
                continue
            grid = answers[i] if i in correct else [[9]]
            parsed = i in correct or i in repaired
            row = {"task": task, "test_index": index, "attempt": 1, "parsed": parsed, "finish": "stop",
                   "usage": {"prompt_tokens": 20, "completion_tokens": 100, "total_tokens": 120},
                   "grid": grid if parsed else None, "raw_grid": frame.forward(grid) if parsed else None,
                   **frame.metadata()}
            if i in repaired:
                row.update(repair_requested=True, initial_parsed=False, initial_finish="stop",
                           initial_usage=copy.deepcopy(row["usage"]), repair_parsed=True, repair_finish="stop",
                           repair_grid=grid, repair_raw_grid=frame.forward(grid),
                           repair_usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                           usage={"prompt_tokens": 30, "completion_tokens": 110, "total_tokens": 140})
            rows.append(row)
            sub[task] = [{"attempt_1": grid if parsed else [[0]], "attempt_2": [[0]]}]
        (path / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        write_json(path / "submission.json", sub)
        write_json(path / "run_manifest.json", {"targets": keys, **frame.metadata()})
        return path

    reference = run("reference", {0, 1})
    identity = run("identity", {0, 1}, repaired={1, 2})
    rot90 = run("rot90", {2, 3}, frame=GridFrame("rot90", 42))
    identity2 = run("identity2", {1, 2})
    q21 = tmp_path / "q21"
    q21.mkdir()
    snapshots = []
    for i, (task, index) in enumerate(keys):
        grid = answers[i] if i in {0, 2} else None
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        finish = "length" if i == 2 else "stop"
        direct = {"phase": "direct", "usage": usage, "finish": finish, "model_grid": grid, "seconds": 1}
        row = {"task": task, "test_index": index, "attempt": 1, "mode": "direct_then_program",
               "candidate_d": grid, "direct_usage": usage, "direct_finish": finish,
               "usage": usage, "rounds": [direct], "finish": finish}
        snapshots.append(copy.deepcopy(row))
        row.update(usage={"completion_tokens": 99999}, finish="stop", error="later program failed")
        row["rounds"].append({"phase": "program", "usage": {"completion_tokens": 99979}})
        snapshots.append(row)
    (q21 / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in snapshots))
    return {**paths, "reference": reference, "q21": q21,
            "runs": {"identity": identity, "rot90": rot90, "identity2": identity2}, "make_run": run}


def analyze(f, runs=None, xhigh=True):
    return scorer.analyze(f["runs"] if runs is None else runs, f["reference"],
                          f["targets"], f["challenges"], f["solutions"],
                          xhigh_run=f["q21"] if xhigh else None, expected_outputs=4)


def test_run_repairs_costs_and_both_slot_two_unions(fixture):
    result = analyze(fixture)
    identity = result["runs"]["identity"]
    assert identity["solves"] == 2  # an unparsed [[0]] matching t2 is masked in the baseline, too
    assert identity["repair"]["eligible_eos_outputs"] == 3
    assert identity["repair"]["recovered_answers"] == 2
    assert identity["repair"]["recovered_correct"] == 1
    assert identity["repair"]["precision"] == 0.5
    assert identity["repair"]["answer_yield_per_request"] == 1
    assert identity["repair"]["answer_yield_per_eligible"] == 2 / 3
    assert identity["tokens"]["completion_tokens"] == 420
    assert identity["initial_tokens"]["completion_tokens"] == 400
    assert identity["repair"]["tokens"]["completion_tokens"] == 20
    assert identity["tokens"]["completion_tokens_per_solve"] == 210
    assert identity["vs_baselines"]["arm_e"]["cost"]["tokens_per_solve_ratio"] == 1.05
    assert result["pairwise_unions"]["identity+rot90"]["solves"] == 4
    assert result["pairwise_unions"]["identity+rot90"]["tokens"]["completion_tokens"] == 820
    assert result["pairwise_unions"]["identity+identity2"]["solves"] == 3
    assert result["baselines"]["arm_e"]["solves"] == 2
    versus = result["runs"]["rot90"]["vs_baselines"]["arm_e"]["full_panel_missing_unsolved"]
    assert versus["outputs"] == 4 and versus["new_vs_right"] == 2 and versus["lost_vs_right"] == 2
    assert result["pairwise_unions"]["identity+rot90"]["complete"]
    assert len(result["sha256"]) >= 8
    text = scorer.markdown(result)
    assert "identity+rot90" in text and "three-candidate diagnostic" in text


def test_q21_uses_only_frozen_direct_candidate_and_usage(fixture):
    result = analyze(fixture)
    direct = result["baselines"]["xhigh_q21_D"]
    assert direct["solves"] == 2 and direct["stop_only_solves"] == 1
    assert direct["tokens"]["completion_tokens"] == 80  # excludes later cumulative program costs
    assert direct["request_seconds"] == 4
    assert result["runs"]["rot90"]["vs_baselines"]["xhigh_q21_D"]["matched_returned"]["outputs"] == 4


def test_partial_runs_keep_fixed_denominator_and_matched_subset(fixture):
    partial = fixture["make_run"]("partial", {0, 2}, missing={1, 3})
    result = analyze(fixture, {"partial": partial, "identity": fixture["runs"]["identity"]})
    stats = result["runs"]["partial"]
    assert stats["outputs"] == 4 and stats["observed_outputs"] == 2
    assert stats["solves"] == 2 and not stats["complete"] and not stats["usage_complete"]
    assert stats["vs_baselines"]["arm_e"]["matched_returned"]["outputs"] == 2
    pair = result["pairwise_unions"]["partial+identity"]
    assert pair["outputs"] == 4 and pair["solves"] == 3
    assert pair["both_returned_outputs"] == 2 and not pair["complete"]


@pytest.mark.parametrize("tamper", ["inverse", "submission", "usage", "palette", "targets", "duplicate"])
def test_rejects_invalid_frame_candidate_cost_or_panel_provenance(fixture, tamper):
    run = fixture["runs"]["identity"]
    path = run / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if tamper == "inverse":
        rows[0]["raw_grid"] = [[9]]
    elif tamper == "submission":
        sub = scorer.read_json(run / "submission.json")
        sub["t0"][0]["attempt_1"] = [[9]]
        write_json(run / "submission.json", sub)
    elif tamper == "usage":
        rows[1]["usage"]["completion_tokens"] += 10
    elif tamper == "palette":
        rows[0]["color_perm"] = list(reversed(range(10)))
    elif tamper == "targets":
        manifest = scorer.read_json(run / "run_manifest.json")
        manifest["targets"] = [["t0", 0]]
        write_json(run / "run_manifest.json", manifest)
    elif tamper == "duplicate":
        rows.append(rows[0])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        analyze(fixture)


def test_baseline_only_and_missing_xhigh_are_explicit(fixture):
    fixture["q21"] = fixture["q21"].parent / "not_copied"
    result = analyze(fixture, {})
    assert result["runs"] == {} and result["pairwise_unions"] == {}
    assert result["xhigh_status"] == "unavailable" and result["baselines"]["arm_e"]["solves"] == 2


def test_pending_run_is_not_presented_as_complete_zero_cost(fixture):
    path = fixture["reference"].parent / "pending"
    result = analyze(fixture, {"pending": path})
    stats = result["runs"]["pending"]
    assert stats["state"] == "not_started" and not stats["complete"] and not stats["usage_complete"]
    assert len(stats["unreturned_outputs"]) == 4


def test_unknown_repair_cost_is_flagged_and_never_counted_twice(fixture):
    run = fixture["runs"]["identity"]
    path = run / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[3].update(repair_requested=True, initial_parsed=False, initial_finish="stop",
                   initial_usage=copy.deepcopy(rows[3]["usage"]), repair_parsed=False,
                   repair_grid=None, repair_raw_grid=None, repair_usage=None, repair_error="TimeoutError")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stats = analyze(fixture)["runs"]["identity"]
    assert stats["tokens"]["completion_tokens"] == 420 and stats["repairs_without_usage"] == 1
    assert stats["complete"] and not stats["usage_complete"]
    assert stats["repair"]["requests"] == 3
