#!/usr/bin/env python3
"""Fail-closed consolidation of the width-2048 post-TTT RL queue."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any


RUN_NAMES = {
    "reinforce": "drm_w2048_step1600k_ttt5k_rl_improvement_20260808",
    "adamw": "drm_w2048_step1600k_ttt5k_rl_adamw_full_eval_20260808",
    "replication": "drm_w2048_step1600k_ttt5k_confidence_rl_replication_20260809",
    "dps": "drm_w2048_step1600k_ttt5k_denoising_progress_rl_20260809",
    "entropy": "drm_w2048_step1600k_ttt5k_entropy_boundary_rl_20260809",
    "trajectory": "drm_w2048_step1600k_ttt5k_trajectory_delta_rl_20260809",
    "gspo4": "drm_w2048_step1600k_ttt5k_gspo4_rl_20260809",
    "critic": "drm_w2048_step1600k_ttt5k_path_critic_rl_20260809",
    "gspo12": "drm_w2048_step1600k_ttt5k_gspo12_rl_20260809",
    "gdsd": "drm_w2048_step1600k_ttt5k_gdsd_tlc_rl_20260809",
    "egspo_sa": "drm_w2048_step1600k_ttt5k_egspo_sa_rl_20260809",
    "pairwise_dpo": "drm_w2048_step1600k_ttt5k_pairwise_dpo_rl_20260809",
    "trafl": "drm_w2048_step1600k_ttt5k_trafl_rl_20260809",
    "rspo": "drm_w2048_step1600k_ttt5k_rspo_rl_20260809",
}


def _read(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"missing required result artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_row(row: dict[str, Any], *, views: int) -> dict[str, Any]:
    normalized = dict(row)
    for key in ("pass@1", "pass@2", "pass@5", "pass@10", f"pass@{views}"):
        value = float(normalized[key])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid {key}={value!r}")
        normalized[key] = value
    for key in ("cell_accuracy", "shape_accuracy"):
        if normalized.get(key) is not None:
            value = float(normalized[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"invalid {key}={value!r}")
            normalized[key] = value
    normalized["pass@max"] = normalized[f"pass@{views}"]
    normalized["airv_views"] = views
    return normalized


def _metrics_row(
    path: Path,
    *,
    arm: str,
    views: int,
    expected_checkpoint: str | None = None,
) -> dict[str, Any]:
    payload = _read(path)
    if expected_checkpoint is not None and payload.get("checkpoint") != expected_checkpoint:
        raise ValueError(
            f"checkpoint mismatch in {path}: {payload.get('checkpoint')} != "
            f"{expected_checkpoint}"
        )
    metrics = payload["metrics"]
    prefix = "ARC/arc2_holdout30"
    row = {
        "arm": arm,
        "checkpoint": payload["checkpoint"],
        "step": int(payload["step"]),
        **{
            f"pass@{k}": metrics[f"{prefix}/pass@{k}"]
            for k in (1, 2, 5, 10, views)
        },
        "cell_accuracy": metrics["all"]["accuracy"],
        "shape_accuracy": metrics["all"].get("shape_accuracy"),
    }
    return _validate_row(row, views=views)


def _winner(path: Path, *, nested: bool = False) -> dict[str, Any]:
    payload = _read(path)
    row = payload["winner"] if nested else payload
    if "checkpoint" not in row:
        raise ValueError(f"winner lacks checkpoint: {path}")
    if "rl_step" not in row and "rollout_step" not in row:
        raise ValueError(f"winner lacks RL step: {path}")
    return row


def _compact_winner(row: dict[str, Any], *, arm: str) -> dict[str, Any]:
    compact = dict(row)
    compact["arm"] = arm
    compact["step"] = int(row.get("rl_step", row.get("rollout_step")))
    return _validate_row(compact, views=32)


def _assert_complete(run: Path, marker: str) -> None:
    path = run / marker
    if not path.is_file():
        raise FileNotFoundError(f"run is not complete: {path}")


def _confidence_row(run: Path, winner: dict[str, Any], arm: str, views: int) -> dict[str, Any]:
    step = int(winner.get("rl_step", winner.get("rollout_step")))
    path = run / "evals" / "confidence" / f"airv{views}" / f"step_{step}" / "metrics.json"
    return _metrics_row(
        path,
        arm=arm,
        views=views,
        expected_checkpoint=winner["checkpoint"],
    )


def collect(runs_root: Path) -> dict[str, Any]:
    runs = {key: runs_root / name for key, name in RUN_NAMES.items()}
    for key, marker in (
        ("dps", "DENOISING_PROGRESS_RL_COMPLETE"),
        ("entropy", "ENTROPY_BOUNDARY_RL_COMPLETE"),
        ("trajectory", "TRAJECTORY_DELTA_RL_COMPLETE"),
        ("gspo4", "GSPO4_RL_COMPLETE"),
        ("critic", "PATH_CRITIC_RL_COMPLETE"),
        ("gdsd", "GDSD_TLC_RL_COMPLETE"),
        ("pairwise_dpo", "PAIRWISE_DPO_RL_COMPLETE"),
        ("trafl", "TRAFL_RL_COMPLETE"),
        ("rspo", "RSPO_RL_COMPLETE"),
    ):
        _assert_complete(runs[key], marker)
    _assert_complete(runs["gspo12"], "GSPO12_DECISION_COMPLETE")
    gspo12_decision = _read(runs["gspo12"] / "decision.json")
    run_gspo12 = bool(gspo12_decision["run_gspo12"])
    if run_gspo12:
        _assert_complete(runs["gspo12"], "GSPO12_RL_COMPLETE")
        if (runs["gspo12"] / "GSPO12_SKIPPED").exists():
            raise ValueError("GSPO-12 cannot be both complete and skipped")
    else:
        _assert_complete(runs["gspo12"], "GSPO12_SKIPPED")
        if (runs["gspo12"] / "GSPO12_RL_COMPLETE").exists():
            raise ValueError("skipped GSPO-12 cannot have a completion marker")
    _assert_complete(runs["egspo_sa"], "EGSPO_SA_DECISION_COMPLETE")
    egspo_decision = _read(runs["egspo_sa"] / "decision.json")
    run_egspo_sa = bool(egspo_decision["run_egspo_sa"])
    if run_egspo_sa:
        _assert_complete(runs["egspo_sa"], "EGSPO_SA_RL_COMPLETE")
        if (runs["egspo_sa"] / "EGSPO_SA_SKIPPED").exists():
            raise ValueError("EGSPO-SA cannot be both complete and skipped")
    else:
        _assert_complete(runs["egspo_sa"], "EGSPO_SA_SKIPPED")
        if (runs["egspo_sa"] / "EGSPO_SA_RL_COMPLETE").exists():
            raise ValueError("skipped EGSPO-SA cannot have a completion marker")

    original_summary = _read(runs["reinforce"] / "airv32_summary.json")
    control = _compact_winner(original_summary["control"], arm="control")
    reinforce = _compact_winner(
        _winner(runs["reinforce"] / "winner.json"),
        arm="generalized_reinforce",
    )
    adamw = _compact_winner(
        _winner(runs["adamw"] / "winner.json"), arm="adamw_reinforce"
    )
    dps = _compact_winner(_winner(runs["dps"] / "winner.json"), arm="dps_0.1")
    entropy = _compact_winner(
        _winner(runs["entropy"] / "winner.json"), arm="entropy_topk4"
    )
    trajectory = _compact_winner(
        _winner(runs["trajectory"] / "summary.json", nested=True),
        arm="trajectory_delta_0.1",
    )
    gspo4 = _compact_winner(
        _winner(runs["gspo4"] / "winner.json"), arm="gspo4"
    )
    critic = _compact_winner(
        _winner(runs["critic"] / "winner.json"), arm="path_critic_gae_0.1"
    )
    gdsd = _compact_winner(
        _winner(runs["gdsd"] / "winner.json"), arm="gdsd_tlc_psi0.5"
    )
    pairwise_dpo = _compact_winner(
        _winner(runs["pairwise_dpo"] / "winner.json"),
        arm="pairwise_dpo_beta1",
    )
    trafl = _compact_winner(
        _winner(runs["trafl"] / "winner.json"),
        arm="trafl_beta1_k4",
    )
    rspo = _compact_winner(
        _winner(runs["rspo"] / "winner.json"),
        arm="rspo_lambda001_k2",
    )
    egspo_sa = (
        _compact_winner(
            _winner(runs["egspo_sa"] / "winner.json"),
            arm="egspo_sa_lambda1",
        )
        if run_egspo_sa
        else None
    )
    gspo12 = (
        _compact_winner(
            _winner(runs["gspo12"] / "winner.json"), arm="gspo12"
        )
        if run_gspo12
        else None
    )

    canonical = {
        key: control[key]
        for key in ("pass@1", "pass@2", "pass@5", "pass@10", "pass@32")
    }
    baseline_runs = [
        ("dps", runs["dps"], "random_airv32_summary.json"),
        ("entropy", runs["entropy"], "random_airv32_summary.json"),
        ("trajectory", runs["trajectory"], "summary.json"),
        ("gspo4", runs["gspo4"], "random_airv32_summary.json"),
        ("critic", runs["critic"], "random_airv32_summary.json"),
        ("gdsd", runs["gdsd"], "random_airv32_summary.json"),
        (
            "pairwise_dpo",
            runs["pairwise_dpo"],
            "random_airv32_summary.json",
        ),
        ("trafl", runs["trafl"], "random_airv32_summary.json"),
        ("rspo", runs["rspo"], "random_airv32_summary.json"),
    ]
    if run_gspo12:
        baseline_runs.append(
            ("gspo12", runs["gspo12"], "random_airv32_summary.json")
        )
    if run_egspo_sa:
        baseline_runs.append(
            ("egspo_sa", runs["egspo_sa"], "random_airv32_summary.json")
        )
    for name, run, summary_name in baseline_runs:
        baseline = _read(run / summary_name)["baselines"]["control"]
        observed = {key: float(baseline[key]) for key in canonical}
        if observed != canonical:
            raise ValueError(f"{name} used a different random AIRV-32 control")

    confidence: dict[str, list[dict[str, Any]]] = {}
    for views in (32, 128):
        rows = [
            _metrics_row(
                runs["reinforce"]
                / "evals"
                / "confidence_control"
                / f"airv{views}"
                / "step_5000"
                / "metrics.json",
                arm="control",
                views=views,
            ),
            _metrics_row(
                runs["reinforce"]
                / "evals"
                / "confidence_combined"
                / f"airv{views}"
                / "step_200"
                / "metrics.json",
                arm="generalized_reinforce_seed820081",
                views=views,
                expected_checkpoint=reinforce["checkpoint"],
            ),
            _confidence_row(runs["dps"], dps, "dps_0.1", views),
            _confidence_row(
                runs["entropy"], entropy, "entropy_topk4", views
            ),
            _confidence_row(runs["gspo4"], gspo4, "gspo4", views),
            _confidence_row(runs["critic"], critic, "path_critic_gae_0.1", views),
            _confidence_row(runs["gdsd"], gdsd, "gdsd_tlc_psi0.5", views),
            _confidence_row(
                runs["pairwise_dpo"],
                pairwise_dpo,
                "pairwise_dpo_beta1",
                views,
            ),
            _confidence_row(
                runs["trafl"],
                trafl,
                "trafl_beta1_k4",
                views,
            ),
            _confidence_row(
                runs["rspo"],
                rspo,
                "rspo_lambda001_k2",
                views,
            ),
        ]
        if gspo12 is not None:
            rows.append(_confidence_row(runs["gspo12"], gspo12, "gspo12", views))
        if egspo_sa is not None:
            rows.append(
                _confidence_row(
                    runs["egspo_sa"],
                    egspo_sa,
                    "egspo_sa_lambda1",
                    views,
                )
            )
        replication = _read(runs["replication"] / "summary.json")
        replication_row = next(
            row for row in replication["replication"]
            if int(row["airv_views"]) == views
        )
        rows.insert(
            2,
            _validate_row(
                {
                    **replication_row,
                    "arm": "generalized_reinforce_seed20260809",
                    "step": int(replication_row["rl_step"]),
                    "checkpoint": str(runs["replication"] / "arm" / "step_200"),
                },
                views=views,
            ),
        )
        confidence[str(views)] = rows

    random_airv32 = [
        control,
        reinforce,
        adamw,
        dps,
        entropy,
        trajectory,
        gspo4,
        critic,
        gdsd,
        pairwise_dpo,
        trafl,
        rspo,
    ]
    if gspo12 is not None:
        random_airv32.append(gspo12)
    if egspo_sa is not None:
        random_airv32.append(egspo_sa)
    return {
        "protocol": {
            "dataset": "ARC-AGI-2 holdout30; 30 tasks, 50 queries",
            "selection": "random AIRV-32; pass@2, pass@1, pass@5, pass@10, cell",
            "confirmation": "confidence AIRV-32 and AIRV-128 with eval seed 20260808",
            "warning": "winner selection is exploratory across milestones; confidence is confirmation, not reselection",
            "gspo12_decision": gspo12_decision,
            "egspo_sa_decision": egspo_decision,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_airv32": random_airv32,
        "confidence": confidence,
    }


def _markdown_table(rows: list[dict[str, Any]], title: str) -> str:
    lines = [
        f"## {title}",
        "",
        "| Arm | Step | Top-1 | Top-2 | Top-5 | Top-10 | Top-max | Cell | Shape |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        pct = lambda value: "—" if value is None else f"{100 * float(value):.2f}%"
        lines.append(
            "| {arm} | {step} | {p1} | {p2} | {p5} | {p10} | {pmax} | {cell} | {shape} |".format(
                arm=row["arm"],
                step=row["step"],
                p1=pct(row["pass@1"]),
                p2=pct(row["pass@2"]),
                p5=pct(row["pass@5"]),
                p10=pct(row["pass@10"]),
                pmax=pct(row["pass@max"]),
                cell=pct(row.get("cell_accuracy")),
                shape=pct(row.get("shape_accuracy")),
            )
        )
    return "\n".join(lines)


def render_markdown(summary: dict[str, Any]) -> str:
    sections = [
        "# Width-2048 Post-TTT RL Queue Results",
        "",
        summary["protocol"]["warning"],
        "",
        _markdown_table(summary["random_airv32"], "Random AIRV-32 selection"),
    ]
    for views in (32, 128):
        sections.extend(
            ("", _markdown_table(summary["confidence"][str(views)], f"Confidence AIRV-{views}"))
        )
    return "\n".join(sections) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = collect(args.runs_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "combined_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "combined_summary.md").write_text(
        render_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
