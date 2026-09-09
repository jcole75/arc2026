import json
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_opencode_task_triage_forecast_20260909.py"
SPEC = importlib.util.spec_from_file_location("triage_forecast_evaluator", SCRIPT)
evaluator = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(evaluator)


TASK_IDS = [f"t{index:02d}" for index in range(15)]
CHALLENGE_SHA = "a" * 64
SEEDS = (11, 12)
BUDGET = 100.0


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _make_panel(tmp_path: Path):
    path = tmp_path / "PANEL_MANIFEST.json"
    _write(
        path,
        {
            "schema": evaluator.PANEL_SCHEMA,
            "task_ids": TASK_IDS,
            "task_count": len(TASK_IDS),
            "expected_queries": 20,
            "challenge_sha256": CHALLENGE_SHA,
        },
    )
    return path, evaluator.load_panel_manifest(path)


def _estimate(probability: float):
    return {
        "solve_probability": probability,
        "expected_seconds": 50.0,
        "rule_hypothesis": "synthetic host-only test estimate",
        "uncertainty": "synthetic",
    }


def _make_screen(tmp_path: Path, panel, seed: int, *, missing_receipts=()):
    root = tmp_path / f"screen_{seed}"
    missing_receipts = set(missing_receipts)
    results = []
    for index, task_id in enumerate(TASK_IDS):
        status = "abstain" if task_id == "t14" else "complete"
        estimate = None if status == "abstain" else _estimate(0.2 + (index % 5) * 0.15)
        results.append({"task_id": task_id, "status": status, "estimate": estimate, "seconds": 2.0})
        if task_id in missing_receipts:
            continue
        receipt = {
            "schema": evaluator.SCREEN_RECEIPT_SCHEMA,
            "task_id": task_id,
            "request_seed": seed,
            "status": status,
            "estimate": estimate,
            "seconds": 2.0,
        }
        _write(root / "tasks" / task_id / "RECEIPT.json", receipt)
    _write(
        root / "SUMMARY.json",
        {
            "schema": evaluator.SCREEN_SUMMARY_SCHEMA,
            "status": "complete",
            "seconds": 30.0,
            "panel_sha256": panel["challenge_sha256"],
            "model": "synthetic",
            "base_url": "http://synthetic.invalid",
            "seed": seed,
            "concurrency": 15,
            "task_budget_seconds": BUDGET,
            "task_order": TASK_IDS,
            "task_count": len(TASK_IDS),
            "results": results,
            "full_token_lower_bounds": {
                "prompt_tokens": 150,
                "completion_tokens": 300,
                "total_tokens": 450,
            },
            "shadow_only": True,
            "query_outputs_read": False,
            "solver_code_executed": False,
            "sorting_or_routing": False,
        },
    )
    return root


def _make_ledger(tmp_path: Path, panel, *, budget=BUDGET, seeds=SEEDS):
    records = []
    for seed in seeds:
        for task_id in TASK_IDS:
            # An omitted row is an unknown outcome, kept distinct from an
            # observed zero.  This is the seed-12 t13 case below.
            if seed == 12 and task_id == "t13":
                continue
            if seed == 11 and task_id in {"t02", "t04"}:
                records.append(
                    {
                        "task_id": task_id,
                        "seed": seed,
                        "observed_through_budget": False,
                        "fractional_top2_credit": None,
                        "elapsed_horizon_seconds": 20.0,
                        "outcome_class": (
                            "unknown" if task_id == "t02" else "censored_or_insufficient_evidence"
                        ),
                    }
                )
                continue
            if seed == 11 and task_id == "t03":
                records.append(
                    {
                        "task_id": task_id,
                        "seed": seed,
                        "observed_through_budget": False,
                        "fractional_top2_credit": None,
                        "elapsed_horizon_seconds": 20.0,
                        "outcome_class": "infrastructure_invalid",
                    }
                )
                continue
            solved = (seed == 11 and task_id in {"t00", "t05"}) or (seed == 12 and task_id == "t00")
            credit = 1.0 if task_id == "t00" else (0.5 if solved else 0.0)
            records.append(
                {
                    "task_id": task_id,
                    "seed": seed,
                    "observed_through_budget": True,
                    "fractional_top2_credit": credit,
                    # t01 is deliberately a slow observed zero: it must be
                    # included in forecast error rather than censored away.
                    "elapsed_horizon_seconds": 125.0 if task_id == "t01" else BUDGET,
                    "outcome_class": "solved_within_budget" if credit > 0 else "not_solved_after_adequate_budget",
                }
            )
    path = tmp_path / "HOST_OUTCOME_LEDGER.json"
    _write(
        path,
        {
            "schema": evaluator.OUTCOME_SCHEMA,
            "panel_sha256": panel["challenge_sha256"],
            "solver_budget_seconds": budget,
            "seeds": list(seeds),
            "records": records,
        },
    )
    return path


def test_end_to_end_uses_full_panel_and_separates_unknown_from_observed_zero(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    roots = [
        _make_screen(tmp_path, panel, 11, missing_receipts={"t13"}),
        _make_screen(tmp_path, panel, 12),
    ]
    ledger = _make_ledger(tmp_path, panel)
    result = evaluator.evaluate(panel_path, roots, ledger)

    aggregate = result["aggregate"]
    assert aggregate["denominator_tasks"] == 15
    assert aggregate["full_denominator_task_seed_pairs"] == 30
    assert aggregate["forecast_missing_count"] == 1
    assert aggregate["forecast_abstain_count"] == 2
    assert aggregate["unknown_or_censored_count"] == 2
    assert aggregate["infrastructure_invalid_count"] == 1
    assert aggregate["outcome_missing_count"] == 1
    assert aggregate["top2_credit_sum_status"] == "lower_bound_incomplete"
    assert aggregate["forecast_mse"] is not None
    assert aggregate["uniform_probability_0_5_mse"] is not None
    assert aggregate["forecast_mse"] != aggregate["uniform_probability_0_5_mse"]
    assert result["screen_cost"]["total_tokens_lower_bound"] == 900
    assert result["screen_cost"]["wall_seconds"] == 60.0
    # The fixed descriptive threshold is reported without tuning, and t05 is
    # a positive outcome below it in seed 11.
    assert aggregate["false_negative_threshold_tuned"] is False
    assert aggregate["false_negative_count"] >= 1
    assert result["semantics"]["slow_observed_zero_included"] is True
    coverage = aggregate["forecast_coverage"]
    assert coverage["denominator_task_seed_pairs"] == 30
    assert coverage["complete_count"] == 27
    assert coverage["abstain_count"] == 2
    assert coverage["missing_count"] == 1
    assert coverage["unavailable_count"] == 3
    assert coverage["available_only_metrics"] is True
    assert result["per_seed"][0]["forecast_coverage"]["denominator_tasks"] == 15

    paired = result["paired_task_metrics"]
    assert paired["status"] == "available"
    assert paired["independence_unit"] == "task_id"
    assert paired["task_count"] == 15
    assert paired["seed_count"] == 2
    assert paired["pooled_task_seed_rows_are_not_independent"] is True
    assert paired["paired_forecast_task_count"] == 13
    assert paired["rank_correlation_between_seed_forecasts"] == 1.0
    assert paired["paired_observed_outcome_task_count"] == 11
    assert paired["paired_outcome_agreement_count"] == 10
    assert paired["paired_outcome_disagreement_count"] == 1
    assert paired["paired_eligible_task_count"] == 10
    assert paired["rank_correlation_task_mean_prediction_vs_task_mean_credit"] is not None
    assert "conditional-success estimate" in result["semantics"]["expected_seconds"]


def test_paired_metrics_keep_empty_forecasts_unknown(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    empty_rows = [
        {
            "task_id": task_id,
            "forecast_status": "missing",
            "solve_probability": None,
            "observed_through_budget": False,
            "outcome_class": "unknown",
            "fractional_top2_credit": None,
        }
        for task_id in TASK_IDS
    ]
    result = evaluator._paired_task_metrics(
        [
            {"seed": 11, "rows": empty_rows},
            {"seed": 12, "rows": empty_rows},
        ],
        panel,
    )
    assert result["status"] == "available"
    assert result["task_count"] == 15
    assert result["paired_forecast_task_count"] == 0
    assert result["rank_correlation_between_seed_forecasts"] is None
    assert result["paired_observed_outcome_task_count"] == 0
    assert result["paired_outcome_agreement_fraction"] is None
    assert result["paired_eligible_task_count"] == 0
    assert result["rank_correlation_task_mean_prediction_vs_task_mean_credit"] is None


def test_paired_metrics_require_two_seeds(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    result = evaluator.evaluate(
        panel_path,
        [_make_screen(tmp_path, panel, 11)],
        _make_ledger(tmp_path, panel, seeds=(11,)),
    )
    paired = result["paired_task_metrics"]
    assert paired["status"] == "unavailable"
    assert paired["task_count"] == 15
    assert paired["seed_count"] == 1
    assert paired["reason"] == "paired_metrics_require_exactly_two_forecast_seeds"


def test_rejects_duplicate_forecast_id_and_contradictory_panel_hash(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    root = _make_screen(tmp_path, panel, 11)
    summary_path = root / "SUMMARY.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["results"].append(dict(summary["results"][0]))
    _write(summary_path, summary)
    with pytest.raises(evaluator.EvaluationError, match="duplicate forecast task ID"):
        evaluator.evaluate(panel_path, [root], _make_ledger(tmp_path, panel, seeds=(11,)))

    summary["results"].pop()
    summary["panel_manifest_sha256"] = "b" * 64
    _write(summary_path, summary)
    with pytest.raises(evaluator.EvaluationError, match="manifest hash mismatch"):
        evaluator.evaluate(panel_path, [root], _make_ledger(tmp_path, panel, seeds=(11,)))


def test_rejects_duplicate_or_out_of_range_ledger_records(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    root = _make_screen(tmp_path, panel, 11)
    ledger_path = _make_ledger(tmp_path, panel, seeds=(11,))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["records"].append(dict(ledger["records"][0]))
    _write(ledger_path, ledger)
    with pytest.raises(evaluator.EvaluationError, match="duplicate outcome"):
        evaluator.evaluate(panel_path, [root], ledger_path)

    ledger["records"].pop()
    ledger["records"][0]["fractional_top2_credit"] = 1.5
    _write(ledger_path, ledger)
    with pytest.raises(evaluator.EvaluationError, match=r"in \[0,1\]"):
        evaluator.evaluate(panel_path, [root], ledger_path)


def test_rejects_budget_mismatch_and_observed_record_before_horizon(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    root = _make_screen(tmp_path, panel, 11)
    ledger_path = _make_ledger(tmp_path, panel, budget=99.0, seeds=(11,))
    with pytest.raises(evaluator.EvaluationError, match="does not match"):
        evaluator.evaluate(panel_path, [root], ledger_path)

    ledger_path = _make_ledger(tmp_path, panel, seeds=(11,))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    observed = next(record for record in ledger["records"] if record["observed_through_budget"])
    observed["elapsed_horizon_seconds"] = 99.0
    _write(ledger_path, ledger)
    with pytest.raises(evaluator.EvaluationError, match="ends before B"):
        evaluator.evaluate(panel_path, [root], ledger_path)


def test_missing_cost_is_unavailable_not_zero(tmp_path):
    panel_path, panel = _make_panel(tmp_path)
    root = _make_screen(tmp_path, panel, 11)
    summary_path = root / "SUMMARY.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.pop("seconds")
    summary.pop("full_token_lower_bounds")
    _write(summary_path, summary)
    result = evaluator.evaluate(panel_path, [root], _make_ledger(tmp_path, panel, seeds=(11,)))
    cost = result["screen_cost"]
    assert cost["wall_seconds"] is None
    assert cost["wall_seconds_available"] is False
    assert cost["total_tokens_lower_bound"] is None
    assert cost["token_lower_bounds_available"] is False
