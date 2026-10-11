import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/order_policy_sim.py"
SPEC = importlib.util.spec_from_file_location("order_sim", SCRIPT)
sim = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sim
SPEC.loader.exec_module(sim)


def schedule(ids, samples, streams=1, tok_s=10, seconds=100, **kwargs):
    return sim.simulate_schedule(ids, samples, {t: i for i, t in enumerate(samples)}, streams, tok_s, seconds,
                                 first_cap=kwargs.pop("first_cap", 10000), second_cap=kwargs.pop("second_cap", 10000),
                                 launch_reserve=kwargs.pop("launch_reserve", 0), hard_reserve=0,
                                 min_useful_tokens=1, deadline_cap_tok_s=1000, **kwargs)


def test_parallel_lanes_spend_inflight_tokens_without_banking_unfinished_answers():
    samples = {"a": [sim.OutputSample(100, [[1]])], "b": [sim.OutputSample(200, [[2]])]}
    r = schedule(["a", "b"], samples, streams=2, tok_s=20, seconds=15)
    assert r["outputs_started"] == 2
    assert r["outputs_reached"] == 1
    assert r["bank"] == {(0, 0): [[[1]]]}
    assert r["completion_tokens"] == 250


def test_first_cap_loses_answer_skips_sg_and_continues_frozen_chain():
    samples = {"t": [sim.OutputSample(200, [[1]], second_tokens=100, second_grid=[[2]]), sim.OutputSample(30, [[3]])]}
    r = schedule(["t"], samples, first_cap=100, seconds=100)
    assert r["followups_asked"] == 0
    assert r["cap_hits"] == 1
    assert r["outputs_reached"] == 2
    assert r["bank"] == {(0, 1): [[[3]]]}
    assert r["completion_tokens"] == 130


def test_sg_cost_cap_and_distinctness_before_next_output():
    # SG's minimum launch cap is 2048, matching the production client.
    sample = sim.OutputSample(100, [[1]], second_tokens=3000, second_grid=[[2]])
    r = schedule(["t"], {"t": [sample]}, second_cap=2048, seconds=1000)
    assert r["followups_asked"] == r["followups_returned"] == 1
    assert r["cap_hits"] == 1
    assert r["bank"] == {(0, 0): [[[1]]]}
    assert r["completion_tokens"] == 2148
    same = schedule(["t"], {"t": [sim.OutputSample(100, [[1]], second_tokens=100, second_grid=[[1]])]})
    assert same["followups_returned"] == 1
    assert len(same["bank"][(0, 0)]) == 1


def test_launch_reserve_prevents_starting_next_task_and_existing_tasks_can_drain():
    samples = {"a": [sim.OutputSample(600, [[1]])], "b": [sim.OutputSample(10, [[2]])]}
    r = schedule(["a", "b"], samples, seconds=100, launch_reserve=50)
    assert r["outputs_started"] == r["outputs_reached"] == 1


def test_native_capped_record_counts_as_cap_hit():
    r = schedule(["t"], {"t": [sim.OutputSample(100, None, "length")]}, first_cap=100)
    assert r["cap_hits"] == 1
    assert r["outputs_answered"] == 0


def test_native_followup_cap_is_counted_even_at_exact_token_limit():
    sample = sim.OutputSample(100, [[1]], second_tokens=2048, second_finish="length")
    r = schedule(["t"], {"t": [sample]}, second_cap=2048, seconds=1000)
    assert r["cap_hits"] == 1
    assert r["followups_returned"] == 1


def test_deadline_cap_cannot_credit_a_late_answer_from_a_long_saved_turn():
    sample = sim.OutputSample(200, [[1]])
    r = sim.simulate_schedule(["t"], {"t": [sample]}, {"t": 1}, 1, 100, 10,
                             first_cap=1000, launch_reserve=0, hard_reserve=0,
                             deadline_cap_tok_s=10, min_useful_tokens=1)
    assert r["outputs_reached"] == 1
    assert r["bank"] == {}
    assert r["cap_hits"] == 1
    assert r["completion_tokens"] == 95


def test_direct_first_merge_is_not_oracle_and_duplicate_leaves_nv_slot():
    truth = {"t": [[[3]]]}
    nv = {"t": [{"attempt_1": [[3]], "attempt_2": [[4]]}]}
    assert sim.score_bank(["t"], {(0, 0): [[[1]], [[2]]]}, truth, nv)["solved_outputs"] == 0
    assert sim.score_bank(["t"], {(0, 0): [[[1]]]}, truth, nv)["solved_outputs"] == 1


def test_task_macro_and_output_pass2_differ_for_multi_output_tasks():
    r = sim.score_bank(["a", "b"], {(0, 0): [[[1]]]}, {"a": [[[1]]], "b": [[[2]], [[2]], [[2]]]})
    assert r["pass2_outputs"] == .25
    assert r["pass2_task_macro"] == .5


def test_task_mix_frozen_reproducible_and_scheduling_label_blind():
    ch = {"a": {"train": [], "test": [{"input": [[1]]}]},
          "b": {"train": [], "test": [{"input": [[1] * 10]}]}}
    samples = {"a": [sim.OutputSample(100, [[1]])], "b": [sim.OutputSample(200, [[2]])]}
    opts = dict(rates={12: 308, 16: 370, 18: 395, 32: 200}, shares=[0, 1, 2, 5], proxy_count=1,
                hidden_tasks=24, replicates=3, seed=42)
    one = sim.project(ch, {"a": [[[1]]], "b": [[[2]]]}, [samples], **opts)
    two = sim.project(ch, {"a": [[[9]]], "b": [[[9]]]}, [samples], **opts)
    assert one["proxy_task_ids"] == ["a"]
    assert len(one["rows"]) == 16
    assert one["expected_total_outputs"]["mean"] == 24
    assert [r["outputs_reached"] for r in one["rows"]] == [r["outputs_reached"] for r in two["rows"]]
    assert one["rows"][0]["direct_pass2_outputs"]["mean"] == 1
    assert two["rows"][0]["direct_pass2_outputs"]["mean"] == 0
    assert one == sim.project(ch, {"a": [[[1]]], "b": [[[2]]]}, [samples], **opts)


def test_loader_missing_tokens_are_conservative_and_duplicate_records_rejected(tmp_path):
    ch = {"t": {"test": [{"input": [[1]]}, {"input": [[2]]}]}}
    p = tmp_path / "records.jsonl"
    r = {"task": "t", "test_index": 0, "attempt": 1, "grid": [[1]], "finish": "stop", "usage": {"completion_tokens": 10}}
    p.write_text(json.dumps(r) + "\n")
    samples, diagnostic = sim.load_samples(ch, p, first_cap=100)
    assert diagnostic["imputed_outputs"] == 1
    assert samples["t"][1] == sim.OutputSample(100, None, "error", imputed=True)
    with pytest.raises(ValueError, match="missing token usage"):
        sim.load_samples(ch, p, missing_policy="error")
    p.write_text((json.dumps(r) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        sim.load_samples(ch, p)


def test_cli_saved_distribution_and_legacy_interface(tmp_path):
    ch, sol, nv, rec, sub = {}, {}, {}, [], {}
    for i in range(4):
        task = f"t{i}"
        ch[task] = {"train": [], "test": [{"input": [[i + 1] * (i + 1)]}]}
        sol[task] = [[[i + 1]]]
        nv[task] = [{"attempt_1": [[i + 1]], "attempt_2": [[0]]}]
        sub[task] = [{"attempt_1": [[i + 1]], "attempt_2": [[i + 1]]}]
        for attempt in (1, 2):
            rec.append({"task": task, "test_index": 0, "attempt": attempt, "grid": [[i + 1]],
                        "finish": "stop", "usage": {"completion_tokens": 100}})
    for name, value in [("ch.json", ch), ("sol.json", sol), ("nvarc93k_sub.json", nv), ("unc_sub.json", sub),
                        ("nvarc_kgmon_admission.json", {"scores": [{"task_id": t, "test_index": 0, "top1_score": i} for i, t in enumerate(ch)]})]:
        (tmp_path / name).write_text(json.dumps(value))
    for sub_path, rec_path in [("unc_sub.json", "unc_rec.jsonl"), ("dc/submission.json", "dc/records.jsonl"),
                               ("ssm16/submission.json", "ssm16/records.jsonl")]:
        (tmp_path / sub_path).parent.mkdir(exist_ok=True)
        (tmp_path / sub_path).write_text(json.dumps(sub))
        (tmp_path / rec_path).write_text("\n".join(map(json.dumps, rec)) + "\n")
    result = subprocess.run([sys.executable, str(SCRIPT), "coverage", "--challenges", str(tmp_path / "ch.json"),
                             "--solutions", str(tmp_path / "sol.json"), "--records", str(tmp_path / "unc_rec.jsonl"),
                             "--tok-s", "308", "--proxy-task-count", "3", "--replicates", "2", "--format", "json"],
                            capture_output=True, text=True, check=True)
    assert len(json.loads(result.stdout)["rows"]) == 16
    legacy = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), str(tmp_path / "sol.json"), str(tmp_path / "ch.json")],
                            capture_output=True, text=True, check=True)
    assert "NVARC alone: 4 / 4" in legacy.stdout
