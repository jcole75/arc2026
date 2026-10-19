#!/usr/bin/env python3
"""Summarize realistic L4 replay receipts without ranking incomplete waves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EXPECTED_ARMS = {
    "tp4_mtp2_replay": {"tp": 4, "replicas": 1, "mtp": 2, "batch": 8192},
    "tp2x2_mtp2_replay": {"tp": 2, "replicas": 2, "mtp": 2, "batch": 8192},
}
WAVES = ("cold", "repeat")
EXPECTED_REQUEST_CONCURRENCIES = (8, 16)
TOTAL_MAX_NUM_SEQS = 16


def _fairness_metadata(arms: list[dict[str, Any]]) -> dict[str, Any]:
    """Expose per-replica and aggregate scheduler capacity beside speed data."""
    arm_rows: dict[str, dict[str, Any]] = {}
    for row in arms:
        config = row.get("arm")
        if not isinstance(config, dict):
            continue
        name = config.get("name")
        replicas = config.get("replicas")
        batch = config.get("batch")
        if not isinstance(name, str) or type(replicas) is not int or replicas <= 0:
            continue
        per_replica_seqs = (
            TOTAL_MAX_NUM_SEQS // replicas
            if TOTAL_MAX_NUM_SEQS % replicas == 0
            else None
        )
        arm_rows[name] = {
            "replicas": replicas,
            "per_replica_max_num_seqs": per_replica_seqs,
            "aggregate_max_num_seqs": (
                per_replica_seqs * replicas if per_replica_seqs is not None else None
            ),
            "per_replica_max_num_batched_tokens": batch if type(batch) is int else None,
            "aggregate_max_num_batched_tokens": (
                batch * replicas if type(batch) is int else None
            ),
        }
    return {
        "request_wave_concurrencies": list(EXPECTED_REQUEST_CONCURRENCIES),
        "total_max_num_seqs_target": TOTAL_MAX_NUM_SEQS,
        "arms": arm_rows,
        "attention_config": {"use_trtllm_attention": False},
        "aggregate_batch_capacity_caveat": (
            "max_num_batched_tokens is configured per vLLM server. TP4 has one "
            "8192-token scheduler; TP2x2 has two independent 8192-token schedulers "
            "(16384 aggregate). The latter is a serving-capacity comparison, not "
            "a claim of equal aggregate scheduler-token limits."
        ),
    }


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"cannot read JSON receipt {path}: {exc}") from exc


def _resolve_receipt(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"receipt path does not exist: {path}")
    for name in ("FINAL_RECEIPT.json", "BENCHMARK_RESULTS.json"):
        matches = sorted(path.rglob(name))
        if matches:
            return matches[-1]
    raise ValueError(f"no FINAL_RECEIPT.json or BENCHMARK_RESULTS.json under {path}")


def _arms(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, dict):
        values = document.get("arms")
        if values is None:
            values = document.get("results")
    else:
        values = document
    if not isinstance(values, list):
        raise ValueError("receipt must contain an arms/results list")
    return [row for row in values if isinstance(row, dict)]


def _wave_is_complete(wave: Any, *, expected_count: int | None = None) -> bool:
    if not isinstance(wave, dict):
        return False
    requested = wave.get("requested")
    complete = wave.get("complete_requests")
    requests = wave.get("requests")
    if (
        type(requested) is not int
        or requested <= 0
        or (expected_count is not None and requested != expected_count)
        or type(complete) is not int
        or complete != requested
        or not isinstance(requests, list)
        or len(requests) != requested
    ):
        return False
    return all(
        isinstance(row, dict) and row.get("status") == "ok" and row.get("valid") is True
        for row in requests
    )


def _case_waves(arm: dict[str, Any]) -> dict[int, dict[str, dict[str, Any]]]:
    waves: dict[int, dict[str, dict[str, Any]]] = {}
    for case in arm.get("cases") or []:
        if not isinstance(case, dict):
            continue
        concurrency = case.get("concurrency")
        if type(concurrency) is not int:
            label = case.get("label")
            if isinstance(label, str) and label.startswith("c") and label[1:].isdigit():
                concurrency = int(label[1:])
        if type(concurrency) is not int or concurrency <= 0:
            continue
        case_waves = waves.setdefault(concurrency, {})
        for label in WAVES:
            wave = case.get(label)
            if isinstance(wave, dict) and label not in case_waves:
                case_waves[label] = wave
    return waves


def _successful_resets(arm: dict[str, Any]) -> tuple[int, int]:
    attempted = 0
    successful = 0
    for case in arm.get("cases") or []:
        if not isinstance(case, dict):
            continue
        cold = case.get("cold")
        receipts = cold.get("reset_receipts") if isinstance(cold, dict) else []
        if not isinstance(receipts, list):
            continue
        attempted += len(receipts)
        successful += sum(
            isinstance(receipt, dict)
            and receipt.get("success") is True
            and receipt.get("status") == "reset_succeeded"
            for receipt in receipts
        )
    return attempted, successful


def _arm_complete(arm: dict[str, Any], *, known_arm_only: bool = True) -> bool:
    config = arm.get("arm") if isinstance(arm.get("arm"), dict) else None
    name = config.get("name") if config is not None else None
    replicas = config.get("replicas") if config is not None else None
    waves = _case_waves(arm)
    attempted, successful = _successful_resets(arm)
    expected_config = EXPECTED_ARMS.get(name)
    return (
        arm.get("status") == "complete"
        and isinstance(name, str)
        and type(replicas) is int
        and replicas >= 1
        and (
            not known_arm_only
            or (
                isinstance(expected_config, dict)
                and config is not None
                and all(config.get(key) == value for key, value in expected_config.items())
            )
        )
        and len(arm.get("cases") or []) == len(EXPECTED_REQUEST_CONCURRENCIES)
        and set(waves) == set(EXPECTED_REQUEST_CONCURRENCIES)
        and all(
            _wave_is_complete(waves[concurrency].get(label), expected_count=concurrency)
            for concurrency in EXPECTED_REQUEST_CONCURRENCIES
            for label in WAVES
        )
        and attempted == successful == replicas * len(EXPECTED_REQUEST_CONCURRENCIES)
    )


def _hashes(wave: dict[str, Any]) -> list[str] | None:
    rows = wave.get("requests")
    if not isinstance(rows, list):
        return None
    values = [row.get("response_sha256") for row in rows if isinstance(row, dict)]
    if len(values) != len(rows) or not values or any(not isinstance(value, str) for value in values):
        return None
    return values


def _select_baseline_arm(
    baseline_arms: list[dict[str, Any]],
    current_name: str,
    requested_name: str | None,
) -> dict[str, Any] | None:
    complete = [arm for arm in baseline_arms if _arm_complete(arm, known_arm_only=False)]
    if requested_name is not None:
        return next((arm for arm in complete if (arm.get("arm") or {}).get("name") == requested_name), None)
    preferred = next(
        (arm for arm in complete if (arm.get("arm") or {}).get("name") == "tp4_mtp2_replay"),
        None,
    )
    if preferred is not None:
        return preferred
    exact = next((arm for arm in complete if (arm.get("arm") or {}).get("name") == current_name), None)
    return exact if exact is not None else complete[0] if len(complete) == 1 else None


def _comparison(
    current_arm: dict[str, Any],
    current_wave: dict[str, Any],
    baseline_arm: dict[str, Any] | None,
    label: str,
    concurrency: int,
) -> dict[str, Any]:
    current_name = (current_arm.get("arm") or {}).get("name")
    row: dict[str, Any] = {
        "arm": current_name,
        "concurrency": concurrency,
        "wave": label,
        "eligible": False,
        "current_tokens_per_second": current_wave.get("completion_tokens_per_second"),
        "current_median_ttft_seconds": current_wave.get("median_ttft_seconds"),
    }
    if not _arm_complete(current_arm):
        row["reason"] = "current_arm_incomplete"
        return row
    if not _wave_is_complete(current_wave, expected_count=concurrency):
        row["reason"] = "current_wave_incomplete"
        return row
    if baseline_arm is None:
        row["reason"] = "baseline_arm_missing_or_incomplete"
        return row
    baseline_wave = _case_waves(baseline_arm).get(concurrency, {}).get(label)
    if not _wave_is_complete(baseline_wave, expected_count=concurrency):
        row["reason"] = "baseline_wave_incomplete"
        return row
    baseline_rate = baseline_wave.get("completion_tokens_per_second")
    current_rate = current_wave.get("completion_tokens_per_second")
    if not isinstance(current_rate, (int, float)) or isinstance(current_rate, bool) or current_rate <= 0:
        row["reason"] = "current_throughput_missing"
        return row
    if not isinstance(baseline_rate, (int, float)) or isinstance(baseline_rate, bool) or baseline_rate <= 0:
        row["reason"] = "baseline_throughput_missing"
        return row
    baseline_ttft = baseline_wave.get("median_ttft_seconds")
    current_ttft = current_wave.get("median_ttft_seconds")
    current_hashes = _hashes(current_wave)
    baseline_hashes = _hashes(baseline_wave)
    matches = None
    match_fraction = None
    if current_hashes is not None and baseline_hashes is not None and len(current_hashes) == len(baseline_hashes):
        matches = sum(
            left == right for left, right in zip(current_hashes, baseline_hashes, strict=True)
        )
        match_fraction = matches / len(current_hashes) if current_hashes else None
    row.update(
        {
            "eligible": True,
            "baseline_arm": (baseline_arm.get("arm") or {}).get("name"),
            "baseline_tokens_per_second": baseline_rate,
            "throughput_ratio_vs_baseline": current_rate / baseline_rate,
            "baseline_median_ttft_seconds": baseline_ttft,
            "ttft_delta_seconds_vs_baseline": (
                current_ttft - baseline_ttft
                if isinstance(current_ttft, (int, float))
                and not isinstance(current_ttft, bool)
                and isinstance(baseline_ttft, (int, float))
                and not isinstance(baseline_ttft, bool)
                else None
            ),
            "response_hash_matches": matches,
            "response_hash_count": len(current_hashes) if current_hashes is not None else None,
            "response_hash_match_fraction": match_fraction,
        }
    )
    return row


def summarize(document: Any, *, baseline: Any = None, baseline_arm: str | None = None) -> dict[str, Any]:
    arms = _arms(document)
    baseline_arms = _arms(baseline) if baseline is not None else arms
    names = {
        (arm.get("arm") or {}).get("name")
        for arm in arms
        if isinstance(arm.get("arm"), dict)
    }
    rows = []
    complete_wave_count = 0
    reset_attempt_count = 0
    reset_success_count = 0
    complete_arm_count = 0
    speed_wins = []
    for arm in arms:
        name = (arm.get("arm") or {}).get("name") if isinstance(arm.get("arm"), dict) else None
        waves = _case_waves(arm)
        attempted, successful = _successful_resets(arm)
        reset_attempt_count += attempted
        reset_success_count += successful
        complete_arm = _arm_complete(arm)
        complete_arm_count += complete_arm
        baseline_for_arm = _select_baseline_arm(baseline_arms, name, baseline_arm)
        for concurrency in EXPECTED_REQUEST_CONCURRENCIES:
            case_waves = waves.get(concurrency, {})
            for label in WAVES:
                wave = case_waves.get(label)
                complete_wave = _wave_is_complete(wave, expected_count=concurrency)
                complete_wave_count += complete_wave
                record = {
                    "arm": name,
                    "status": arm.get("status"),
                    "concurrency": concurrency,
                    "wave": label,
                    "complete": complete_wave,
                    "complete_requests": wave.get("complete_requests") if isinstance(wave, dict) else None,
                    "requested": wave.get("requested") if isinstance(wave, dict) else None,
                    "tokens_per_second": wave.get("completion_tokens_per_second") if complete_wave else None,
                    "median_ttft_seconds": wave.get("median_ttft_seconds") if complete_wave else None,
                    "reset_attempts": attempted,
                    "reset_successes": successful,
                }
                if baseline_arms:
                    record["comparison"] = _comparison(
                        arm,
                        wave or {},
                        baseline_for_arm,
                        label,
                        concurrency,
                    )
                    comparison = record["comparison"]
                    if comparison.get("eligible") and comparison.get("throughput_ratio_vs_baseline", 0) > 1:
                        speed_wins.append(comparison)
                rows.append(record)
    missing = sorted(set(EXPECTED_ARMS) - names)
    failed = [
        {
            "arm": (arm.get("arm") or {}).get("name") if isinstance(arm.get("arm"), dict) else None,
            "status": arm.get("status"),
            "error": arm.get("error"),
        }
        for arm in arms
        if not _arm_complete(arm)
    ]
    complete = (
        len(arms) == len(EXPECTED_ARMS)
        and not missing
        and complete_arm_count == len(EXPECTED_ARMS)
    )
    return {
        "schema": "opencode-l4-realistic-replay-analysis-v1",
        "complete": complete,
        "planned_arms": len(EXPECTED_ARMS),
        "observed_arms": len(arms),
        "complete_arm_count": complete_arm_count,
        "complete_wave_count": complete_wave_count,
        "planned_wave_count": len(EXPECTED_ARMS) * len(EXPECTED_REQUEST_CONCURRENCIES) * len(WAVES),
        "reset_attempt_count": reset_attempt_count,
        "successful_reset_receipt_count": reset_success_count,
        "missing_arms": missing,
        "failed_or_incomplete_arms": failed,
        "baseline_supplied": baseline is not None,
        "baseline_mode": "external" if baseline is not None else "control_arm_in_receipt",
        "fairness": _fairness_metadata(arms),
        "rows": rows,
        "speed_wins": speed_wins,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="FINAL_RECEIPT.json, BENCHMARK_RESULTS.json, or its directory")
    parser.add_argument("--baseline", type=Path, help="optional complete replay receipt to compare against")
    parser.add_argument("--baseline-arm", help="arm name in --baseline to use for every comparison")
    parser.add_argument("--output", type=Path, help="optional summary JSON path")
    args = parser.parse_args(argv)
    receipt_path = _resolve_receipt(args.receipt)
    baseline_path = _resolve_receipt(args.baseline) if args.baseline else None
    summary = summarize(
        _load_json(receipt_path),
        baseline=_load_json(baseline_path) if baseline_path else None,
        baseline_arm=args.baseline_arm,
    )
    summary["receipt"] = str(receipt_path)
    if baseline_path:
        summary["baseline"] = str(baseline_path)
    encoded = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
