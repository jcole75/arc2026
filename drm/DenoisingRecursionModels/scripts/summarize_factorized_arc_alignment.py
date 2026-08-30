#!/usr/bin/env python3
"""Audit and summarize the registered factorized ARC transfer program."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


MODEL_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_MARKER = ".active_token_workspace."
CORE_MARKER = ".active_token_workspace.factorized_core."


def _state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return dict(payload.get("model_state_dict", payload))


def _metrics(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return dict(payload["metrics"]["all"])


def _task_metrics(path: Path, identifiers: list[str]) -> dict[str, dict[str, float]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "puzzle_identifiers",
        "per_example_lm_loss",
        "per_example_cell_accuracy",
    }
    if not required <= set(payload):
        raise ValueError(f"missing per-example outputs in {path}: {required - set(payload)}")
    buckets: dict[str, dict[str, list[float]]] = {}
    for identifier, loss, accuracy in zip(
        payload["puzzle_identifiers"].tolist(),
        payload["per_example_lm_loss"].tolist(),
        payload["per_example_cell_accuracy"].tolist(),
        strict=True,
    ):
        name = identifiers[int(identifier)]
        task_id = name.split("::", 1)[-1].split("|||", 1)[0]
        bucket = buckets.setdefault(task_id, {"lm_loss": [], "cell_accuracy": []})
        bucket["lm_loss"].append(float(loss))
        bucket["cell_accuracy"].append(float(accuracy))
    return {
        task_id: {
            "lm_loss": sum(values["lm_loss"]) / len(values["lm_loss"]),
            "cell_accuracy": sum(values["cell_accuracy"]) / len(values["cell_accuracy"]),
            "views": len(values["lm_loss"]),
        }
        for task_id, values in sorted(buckets.items())
    }


def _freeze_audit(
    source_state: dict[str, torch.Tensor],
    final_state: dict[str, torch.Tensor],
    synthetic_state: dict[str, torch.Tensor],
    trainable_names: list[str],
) -> dict[str, Any]:
    changed_nonadapter = []
    missing_reference = []
    checked_source = 0
    checked_core = 0
    adapter_keys = []
    for key, value in final_state.items():
        if "alignment_" in key:
            adapter_keys.append(key)
            continue
        if CORE_MARKER in key:
            synthetic_key = key.split(CORE_MARKER, 1)[1]
            reference = synthetic_state.get(synthetic_key)
            checked_core += 1
        else:
            reference = source_state.get(key)
            checked_source += 1
        if reference is None:
            missing_reference.append(key)
        elif not torch.equal(value.cpu(), reference.cpu()):
            changed_nonadapter.append(key)
    selected_only_adapters = bool(trainable_names) and all(
        "alignment_" in name for name in trainable_names
    )
    passed = (
        not changed_nonadapter
        and not missing_reference
        and selected_only_adapters
        and bool(adapter_keys)
    )
    return {
        "checked_source_tensors": checked_source,
        "checked_synthetic_core_tensors": checked_core,
        "adapter_tensor_count": len(adapter_keys),
        "trainable_parameter_count": len(trainable_names),
        "selected_only_alignment_parameters": selected_only_adapters,
        "changed_nonadapter_tensors": changed_nonadapter,
        "missing_reference_tensors": missing_reference,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=MODEL_ROOT / "results" / "factorized_arc_alignment_20260810_v1",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    source_checkpoint = (
        MODEL_ROOT
        / "results"
        / "active_token_router_local_20260809_v2"
        / "pilot"
        / "seed42"
        / "active_token"
        / "step_250"
    )
    source_state = _state(source_checkpoint)
    identifiers = json.loads(
        (MODEL_ROOT / "data" / "arc1_smallest20_aug4" / "identifiers.json").read_text(
            encoding="utf-8"
        )
    )
    reports = []
    for seed in (52, 53, 54):
        seed_root = root / f"seed{seed}"
        candidate = _metrics(seed_root / "candidate" / "step_250" / "metrics.json")
        halt = _metrics(seed_root / "halt" / "step_250" / "metrics.json")
        candidate_tasks = _task_metrics(
            seed_root / "candidate" / "step_250" / "predictions" / "all_preds.pt",
            identifiers,
        )
        halt_tasks = _task_metrics(
            seed_root / "halt" / "step_250" / "predictions" / "all_preds.pt",
            identifiers,
        )
        finetune = json.loads(
            (seed_root / "finetune_report.json").read_text(encoding="utf-8")
        )
        adaptation = finetune["adaptation"]
        synthetic_payload = torch.load(
            MODEL_ROOT
            / "results"
            / "factorized_typed_workspace_20260810_v1"
            / f"seed{seed}"
            / "workspace.pt",
            map_location="cpu",
            weights_only=False,
        )
        audit = _freeze_audit(
            source_state,
            _state(seed_root / "step_250"),
            dict(synthetic_payload["workspace"]),
            list(adaptation["trainable_parameter_names"]),
        )
        gate = {
            "lm_loss_no_greater_than_halt": candidate["lm_loss"] <= halt["lm_loss"],
            "cell_accuracy_no_lower_than_halt": candidate["accuracy"] >= halt["accuracy"],
            "residual_rms_above_1e_8": candidate[
                "routed_loop_controller_active_token_residual_rms"
            ]
            > 1e-8,
            "write_rate_is_selective": 0
            < candidate["routed_loop_controller_active_token_write_rate"]
            < 0.95,
            "freeze_audit_passed": audit["passed"],
        }
        gate["passed"] = all(gate.values())
        task_deltas = {
            task_id: {
                "lm_loss_candidate_minus_halt": values["lm_loss"]
                - halt_tasks[task_id]["lm_loss"],
                "cell_accuracy_candidate_minus_halt": values["cell_accuracy"]
                - halt_tasks[task_id]["cell_accuracy"],
                "views": values["views"],
            }
            for task_id, values in candidate_tasks.items()
        }
        reports.append(
            {
                "synthetic_seed": seed,
                "candidate": candidate,
                "halt": halt,
                "delta": {
                    "lm_loss_candidate_minus_halt": candidate["lm_loss"] - halt["lm_loss"],
                    "cell_accuracy_candidate_minus_halt": candidate["accuracy"] - halt["accuracy"],
                },
                "task_deltas": task_deltas,
                "freeze_audit": audit,
                "gate": gate,
            }
        )
    passing = sum(report["gate"]["passed"] for report in reports)
    summary = {
        "format_version": 1,
        "reporting_replay": (
            "identical evaluations rerun only to persist per-example LM loss and cell accuracy"
        ),
        "reports": reports,
        "program_gate": {
            "required_passing_seeds": 2,
            "passing_seeds": passing,
            "passed": passing >= 2,
            "decision": (
                "eligible for further registered research"
                if passing >= 2
                else "stop before reinforcement learning or retuning"
            ),
        },
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Factorized ARC alignment",
        "",
        "| Seed | Candidate LM | HALT LM | LM delta | Candidate cell | HALT cell | Cell delta | Write rate | Residual RMS | Audit | Gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for report in reports:
        candidate, halt, delta = report["candidate"], report["halt"], report["delta"]
        lines.append(
            f"| {report['synthetic_seed']} | {candidate['lm_loss']:.6f} | {halt['lm_loss']:.6f} | "
            f"{delta['lm_loss_candidate_minus_halt']:+.6f} | {candidate['accuracy']:.6f} | "
            f"{halt['accuracy']:.6f} | {delta['cell_accuracy_candidate_minus_halt']:+.6f} | "
            f"{candidate['routed_loop_controller_active_token_write_rate']:.5f} | "
            f"{candidate['routed_loop_controller_active_token_residual_rms']:.8f} | "
            f"{'pass' if report['freeze_audit']['passed'] else 'FAIL'} | "
            f"{'PASS' if report['gate']['passed'] else 'fail'} |"
        )
    lines.extend(
        (
            "",
            f"Decision: **{summary['program_gate']['decision']}** ({passing}/2 passing seeds).",
            "",
            "The six evaluation arms were replayed with identical models, cohort, and seed only to persist per-example LM-loss and cell-accuracy outputs for the paired task ledger.",
            "",
        )
    )
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary["program_gate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
