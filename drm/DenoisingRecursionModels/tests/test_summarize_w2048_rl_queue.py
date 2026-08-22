from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize_w2048_rl_queue import RUN_NAMES, collect, render_markdown


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _row(arm: str, step: int, checkpoint: str, value: float = 0.1) -> dict:
    return {
        "arm": arm,
        "rl_step": step,
        "checkpoint": checkpoint,
        "pass@1": value,
        "pass@2": value,
        "pass@5": value,
        "pass@10": value,
        "pass@32": value,
        "cell_accuracy": 0.8,
        "shape_accuracy": 0.7,
    }


def _metrics(path: Path, checkpoint: str, step: int, views: int, value: float) -> None:
    _write(
        path,
        {
            "checkpoint": checkpoint,
            "step": step,
            "metrics": {
                **{
                    f"ARC/arc2_holdout30/pass@{k}": value
                    for k in (1, 2, 5, 10, views)
                },
                "all": {"accuracy": 0.8, "shape_accuracy": 0.7},
            },
        },
    )


def _fixture(root: Path) -> dict[str, Path]:
    runs = {key: root / name for key, name in RUN_NAMES.items()}
    control = _row("control", 0, "control_checkpoint")
    reinforce = _row("combined", 200, "reinforce_checkpoint", 0.2)
    adamw = _row("adamw", 125, "adamw_checkpoint", 0.21)
    _write(
        runs["reinforce"] / "airv32_summary.json",
        {"control": control, "winner": reinforce},
    )
    _write(runs["reinforce"] / "winner.json", reinforce)
    _write(runs["adamw"] / "winner.json", adamw)

    winners = {
        "dps": _row("dps", 100, "dps_checkpoint", 0.22),
        "entropy": _row("entropy", 100, "entropy_checkpoint", 0.225),
        "trajectory": _row("trajectory", 125, "trajectory_checkpoint", 0.23),
        "gspo4": {
            **_row("gspo4", 150, "gspo_checkpoint", 0.24),
            "rollout_step": 150,
        },
        "critic": _row("critic", 175, "critic_checkpoint", 0.25),
        "gdsd": _row("gdsd", 150, "gdsd_checkpoint", 0.255),
        "pairwise_dpo": _row(
            "pairwise_dpo", 150, "pairwise_dpo_checkpoint", 0.256
        ),
        "trafl": _row("trafl", 175, "trafl_checkpoint", 0.258),
        "rspo": _row("rspo", 150, "rspo_checkpoint", 0.259),
        "egspo_sa": _row("egspo_sa", 175, "egspo_checkpoint", 0.257),
        "gspo12": {
            **_row("gspo12", 125, "gspo12_checkpoint", 0.26),
            "rollout_step": 125,
        },
    }
    marker_names = {
        "dps": "DENOISING_PROGRESS_RL_COMPLETE",
        "entropy": "ENTROPY_BOUNDARY_RL_COMPLETE",
        "trajectory": "TRAJECTORY_DELTA_RL_COMPLETE",
        "gspo4": "GSPO4_RL_COMPLETE",
        "critic": "PATH_CRITIC_RL_COMPLETE",
        "gdsd": "GDSD_TLC_RL_COMPLETE",
        "pairwise_dpo": "PAIRWISE_DPO_RL_COMPLETE",
        "trafl": "TRAFL_RL_COMPLETE",
        "rspo": "RSPO_RL_COMPLETE",
        "egspo_sa": "EGSPO_SA_RL_COMPLETE",
        "gspo12": "GSPO12_RL_COMPLETE",
    }
    summary_names = {
        "dps": "random_airv32_summary.json",
        "entropy": "random_airv32_summary.json",
        "trajectory": "summary.json",
        "gspo4": "random_airv32_summary.json",
        "critic": "random_airv32_summary.json",
        "gdsd": "random_airv32_summary.json",
        "pairwise_dpo": "random_airv32_summary.json",
        "trafl": "random_airv32_summary.json",
        "rspo": "random_airv32_summary.json",
        "egspo_sa": "random_airv32_summary.json",
        "gspo12": "random_airv32_summary.json",
    }
    for key, winner in winners.items():
        run = runs[key]
        run.mkdir(parents=True, exist_ok=True)
        (run / marker_names[key]).touch()
        payload = {"winner": winner, "baselines": {"control": control}}
        _write(run / summary_names[key], payload)
        if key != "trajectory":
            _write(run / "winner.json", winner)

    _write(runs["gspo12"] / "decision.json", {"run_gspo12": True})
    (runs["gspo12"] / "GSPO12_DECISION_COMPLETE").touch()
    _write(runs["egspo_sa"] / "decision.json", {"run_egspo_sa": True})
    (runs["egspo_sa"] / "EGSPO_SA_DECISION_COMPLETE").touch()

    for views in (32, 128):
        _metrics(
            runs["reinforce"]
            / "evals"
            / "confidence_control"
            / f"airv{views}"
            / "step_5000"
            / "metrics.json",
            "control_checkpoint",
            5000,
            views,
            0.1,
        )
        _metrics(
            runs["reinforce"]
            / "evals"
            / "confidence_combined"
            / f"airv{views}"
            / "step_200"
            / "metrics.json",
            "reinforce_checkpoint",
            200,
            views,
            0.2,
        )
        for key in (
            "dps",
            "entropy",
            "gspo4",
            "critic",
            "gdsd",
            "pairwise_dpo",
            "trafl",
            "rspo",
            "egspo_sa",
            "gspo12",
        ):
            winner = winners[key]
            step = int(winner.get("rollout_step", winner["rl_step"]))
            _metrics(
                runs[key]
                / "evals"
                / "confidence"
                / f"airv{views}"
                / f"step_{step}"
                / "metrics.json",
                winner["checkpoint"],
                step,
                views,
                0.2,
            )

    replication_rows = []
    for views in (32, 128):
        replication_rows.append(
            {
                "training_seed": 20260809,
                "eval_seed": 20260808,
                "rl_step": 200,
                "airv_views": views,
                "pass@1": 0.2,
                "pass@2": 0.2,
                "pass@5": 0.2,
                "pass@10": 0.2,
                f"pass@{views}": 0.2,
                "cell_accuracy": 0.8,
                "shape_accuracy": 0.7,
            }
        )
    _write(runs["replication"] / "summary.json", {"replication": replication_rows})
    return runs


def test_collects_only_matched_random_and_confidence_tables(tmp_path: Path) -> None:
    _fixture(tmp_path)
    summary = collect(tmp_path)
    assert len(summary["random_airv32"]) == 14
    assert len(summary["confidence"]["32"]) == 13
    assert len(summary["confidence"]["128"]) == 13
    markdown = render_markdown(summary)
    assert "Random AIRV-32 selection" in markdown
    assert "Confidence AIRV-128" in markdown
    assert "path_critic_gae_0.1" in markdown
    assert "entropy_topk4" in markdown
    assert "gspo12" in markdown
    assert "gdsd_tlc_psi0.5" in markdown
    assert "egspo_sa_lambda1" in markdown
    assert "pairwise_dpo_beta1" in markdown
    assert "trafl_beta1_k4" in markdown
    assert "rspo_lambda001_k2" in markdown


def test_records_a_valid_conditional_skip(tmp_path: Path) -> None:
    runs = _fixture(tmp_path)
    gspo12 = runs["gspo12"]
    (gspo12 / "GSPO12_RL_COMPLETE").unlink()
    (gspo12 / "GSPO12_SKIPPED").touch()
    _write(gspo12 / "decision.json", {"run_gspo12": False})

    summary = collect(tmp_path)
    assert len(summary["random_airv32"]) == 13
    assert summary["protocol"]["gspo12_decision"]["run_gspo12"] is False
    assert "gspo12" not in {row["arm"] for row in summary["random_airv32"]}


def test_records_a_valid_egspo_conditional_skip(tmp_path: Path) -> None:
    runs = _fixture(tmp_path)
    egspo = runs["egspo_sa"]
    (egspo / "EGSPO_SA_RL_COMPLETE").unlink()
    (egspo / "EGSPO_SA_SKIPPED").touch()
    _write(egspo / "decision.json", {"run_egspo_sa": False})

    summary = collect(tmp_path)
    assert len(summary["random_airv32"]) == 13
    assert summary["protocol"]["egspo_sa_decision"]["run_egspo_sa"] is False
    assert "egspo_sa_lambda1" not in {
        row["arm"] for row in summary["random_airv32"]
    }


def test_rejects_mismatched_control(tmp_path: Path) -> None:
    runs = _fixture(tmp_path)
    summary_path = runs["dps"] / "random_airv32_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    payload["baselines"]["control"]["pass@2"] = 0.3
    _write(summary_path, payload)
    with pytest.raises(ValueError, match="different random AIRV-32 control"):
        collect(tmp_path)
