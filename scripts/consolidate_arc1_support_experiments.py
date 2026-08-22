#!/usr/bin/env python3
"""Validate and consolidate the queued ARC1 support-conditioning experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


RUN_NAMES = {
    "w1280": "drm_w1280_codet5_edit_factorial_arc1easy24_20260815",
    "native": "codet5_native_looped_arc1easy24_20260815",
    "w512": "drm_w512_support_codet5_arc1easy24_12k_b64_20260815",
    "large": "drm_w1280_large_support_encoders_arc1easy24_20260815",
}
EXPECTED_ARMS = {
    "w1280": {"control", "codet5_residual", "edit", "edit_codet5"},
    "native": {"source_unmodified", "control", "loop2", "loop3"},
    "w512": {"control64", "se128", "codet5_frozen"},
    "large": {"codet5_large", "giotto_longt5", "t5gemma2_1b", "nvarc_qwen4b"},
}
DRM_METRICS = ("pass_at_1", "pass_at_2", "pass_at_5", "pass_at_10", "pass_at_32")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"dataset tree contains no files: {root}")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(_sha256(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _load_run(key: str, runs_root: Path) -> dict[str, Any]:
    root = runs_root / RUN_NAMES[key]
    for required in ("COMPLETE", "summary.json", "program_manifest.json", "source_contract.sha256"):
        path = root / required
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"{key} missing completed artifact: {path}")
    summary = _read_json(root / "summary.json")
    manifest = _read_json(root / "program_manifest.json")
    if summary.get("status") != "complete":
        raise ValueError(f"{key} summary status is not complete")
    rows = summary.get("rows")
    if not isinstance(rows, list):
        raise TypeError(f"{key} summary rows must be a list")
    arms = {str(row.get("arm")) for row in rows}
    if arms != EXPECTED_ARMS[key]:
        raise ValueError(f"{key} arms mismatch: expected={EXPECTED_ARMS[key]} actual={arms}")
    by_arm = {str(row["arm"]): row for row in rows}
    if len(by_arm) != len(rows):
        raise ValueError(f"{key} contains duplicate arm rows")

    if key != "native":
        for arm, row in by_arm.items():
            for metric in DRM_METRICS:
                value = float(row[metric])
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{key}/{arm} invalid {metric}: {value}")
                count = round(value * 24)
                if abs(value - count / 24) > 1e-8:
                    raise ValueError(f"{key}/{arm} {metric} is not a 24-task rate")
            metrics_path = Path(str(row["metrics_path"]))
            if not metrics_path.is_file():
                raise FileNotFoundError(metrics_path)
    else:
        if summary.get("tokenizer_contract") != "original_codet5_input_and_output":
            raise ValueError("native CodeT5 summary violates tokenizer contract")
        if manifest.get("tokenizer_contract") != "original_codet5_input_and_output":
            raise ValueError("native CodeT5 manifest violates tokenizer contract")
        for arm, row in by_arm.items():
            for numerator, denominator in (
                ("canonical_exact", "canonical_total"),
                ("task_any_view_exact", "task_total"),
                ("view_exact", "view_total"),
            ):
                exact, total = int(row[numerator]), int(row[denominator])
                if not 0 <= exact <= total:
                    raise ValueError(f"native/{arm} invalid {numerator}/{denominator}")

    repair_manifest = None
    repair_path = root / "summary_repair_manifest.json"
    if repair_path.is_file():
        repair_manifest = _read_json(repair_path)
        if repair_manifest.get("status") != "complete":
            raise ValueError(f"{key} summary repair is not complete")
        if repair_manifest.get("repaired_summary_sha256") != _sha256(
            root / "summary.json"
        ):
            raise ValueError(f"{key} repaired summary hash does not match manifest")
        backup = Path(str(repair_manifest.get("backup", "")))
        if not backup.is_file():
            raise FileNotFoundError(f"{key} summary repair backup is missing: {backup}")
        if repair_manifest.get("original_summary_sha256") != _sha256(backup):
            raise ValueError(f"{key} summary repair backup hash does not match manifest")

    prompt_length_audit = None
    prompt_length_audit_sha256 = None
    if key == "large":
        audit_path = root / "prompt_length_preflight.json"
        if not audit_path.is_file():
            raise FileNotFoundError(f"large missing prompt-length audit: {audit_path}")
        prompt_length_audit = _read_json(audit_path)
        prompt_length_audit_sha256 = _sha256(audit_path)
        manifest_audit = manifest.get("prompt_length_audit")
        if not isinstance(manifest_audit, dict):
            raise TypeError("large manifest has no prompt_length_audit object")
        if manifest_audit.get("sha256") != prompt_length_audit_sha256:
            raise ValueError("large prompt-length audit hash does not match manifest")
        if prompt_length_audit.get("query_labels_used") is not False:
            raise ValueError("large prompt-length audit is not query-label-free")
        audit_arms = prompt_length_audit.get("arms")
        if not isinstance(audit_arms, dict) or set(audit_arms) != EXPECTED_ARMS["large"]:
            raise ValueError("large prompt-length audit arm set is incomplete")
        for arm, audit in audit_arms.items():
            if int(audit.get("count", 0)) != 24:
                raise ValueError(f"large/{arm} prompt audit does not cover 24 queries")
            if int(audit.get("over_limit_count", -1)) != 0:
                raise ValueError(f"large/{arm} has prompts exceeding its configured limit")

    return {
        "root": str(root),
        "summary": summary,
        "manifest": manifest,
        "rows_by_arm": by_arm,
        "summary_sha256": _sha256(root / "summary.json"),
        "source_contract_sha256": _sha256(root / "source_contract.sha256"),
        "summary_repair_manifest": repair_manifest,
        "summary_repair_manifest_sha256": (
            _sha256(repair_path) if repair_manifest is not None else None
        ),
        "prompt_length_audit": prompt_length_audit,
        "prompt_length_audit_sha256": prompt_length_audit_sha256,
    }


def _validate_dataset_provenance(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    manifest_fields = {"w1280": "data_path", "w512": "dataset", "large": "dataset"}
    drm_paths = {
        key: Path(str(runs[key]["manifest"][field])).resolve()
        for key, field in manifest_fields.items()
    }
    tree_hashes = {key: _tree_sha256(path) for key, path in drm_paths.items()}
    if len(set(tree_hashes.values())) != 1:
        raise ValueError(f"DRM dataset trees differ: {tree_hashes}")

    reference = drm_paths["w1280"]
    native_dataset = Path(str(runs["native"]["manifest"]["dataset"])).resolve()
    native_manifest_path = native_dataset / "codet5_arc_subset_manifest.json"
    native_manifest = _read_json(native_manifest_path)
    if native_manifest.get("tokenizer_contract") != "original_codet5_input_and_output":
        raise ValueError("native dataset violates the original CodeT5 tokenizer contract")
    if native_manifest.get("task_count") != 24 or native_manifest.get("train_rows") != 792:
        raise ValueError("native dataset does not contain the expected ARC1 easy24 views")
    expected_sources = {
        "identifiers": reference / "identifiers.json",
        "challenges": reference / "source" / "selected_arc1_training_challenges.json",
        "solutions": reference / "source" / "selected_arc1_training_solutions.json",
    }
    actual_source_hashes = native_manifest.get("source_sha256")
    if not isinstance(actual_source_hashes, dict):
        raise TypeError("native dataset manifest has no source_sha256 object")
    expected_source_hashes = {name: _sha256(path) for name, path in expected_sources.items()}
    if actual_source_hashes != expected_source_hashes:
        raise ValueError(
            "native CodeT5 dataset is not derived from the matched DRM source: "
            f"expected={expected_source_hashes} actual={actual_source_hashes}"
        )
    return {
        "drm_tree_sha256": next(iter(tree_hashes.values())),
        "drm_paths": {key: str(path) for key, path in drm_paths.items()},
        "native_dataset": str(native_dataset),
        "native_manifest_sha256": _sha256(native_manifest_path),
        "shared_source_sha256": expected_source_hashes,
    }


def _count(value: Any) -> str:
    rate = float(value)
    return f"{round(rate * 24)}/24 ({rate:.3f})"


def _delta(a: dict[str, Any], b: dict[str, Any], metric: str) -> float:
    return float(a[metric]) - float(b[metric])


def _drm_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Arm | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | Cell acc. | LM loss | Train min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {arm} | {p1} | {p2} | {p5} | {p10} | {p32} | {cell:.4f} | {loss:.4f} | {minutes:.2f} |".format(
                arm=row["arm"],
                p1=_count(row["pass_at_1"]),
                p2=_count(row["pass_at_2"]),
                p5=_count(row["pass_at_5"]),
                p10=_count(row["pass_at_10"]),
                p32=_count(row["pass_at_32"]),
                cell=float(row["cell_accuracy"]),
                loss=float(row["lm_loss"]),
                minutes=float(row["training_seconds"]) / 60,
            )
        )
    return lines


def _build_report(
    runs: dict[str, dict[str, Any]],
    dataset_provenance: dict[str, Any] | None = None,
) -> str:
    w1280 = runs["w1280"]["rows_by_arm"]
    w512 = runs["w512"]["rows_by_arm"]
    native = runs["native"]["rows_by_arm"]
    large = runs["large"]["rows_by_arm"]
    large_reference = dict(w1280["control"])
    large_reference["arm"] = "control (W1280 reference)"
    lines = [
        "# ARC1 support-conditioning suite",
        "",
        "All results are target-tuned engineering measurements on the same 24-task ARC1 easy subset. They are not held-out generalization estimates.",
        "",
        "## Architecture contracts",
        "",
        "- Hybrid DRM arms keep the existing convolutional support encoder and compact DRM grid vocabulary. A frozen pretrained text backbone consumes demonstrations and the query input in its original serialization/tokenizer, summarizes hidden states with mask-aware mean pooling for encoder models or the last non-padding state for causal Qwen, then applies LayerNorm -> Linear -> GELU -> Linear into DRM width. The last projection is initialized to exact zero, making the fork function-preserving before ARC1 updates.",
        "- Parameter audit for the W1280 CodeT5-small hybrid: 41,129,058 parameters in the DRM control; 95,181,346 in the hybrid, comprising the DRM, a 51,753,664-parameter frozen encoder, and a 2,298,624-parameter trainable support projection. Thus 43,427,682 hybrid parameters are trainable.",
        "- The edit prior is a separate observed-only neutral logit prior with zero-start gates; the factorial therefore isolates the text residual, edit prior, and their interaction.",
        "- Native CodeT5 arms keep the complete original encoder, shared embeddings, LM head, and CodeT5 tokenizer on both input and output. The source baseline has zero ARC1 updates; the trained control retains all eight distinct decoder blocks; loop2 reuses blocks [0,7] four times and loop3 reuses [0,3,7] three times.",
        "",
        "## W1280 edit-prior x CodeT5-small factorial",
        "",
        *_drm_table([w1280[name] for name in ("control", "codet5_residual", "edit", "edit_codet5")]),
        "",
        "CodeT5-small minus control: "
        f"pass@1 {_delta(w1280['codet5_residual'], w1280['control'], 'pass_at_1'):+.3f}, "
        f"pass@32 {_delta(w1280['codet5_residual'], w1280['control'], 'pass_at_32'):+.3f}.",
        "",
        "Edit x CodeT5 interaction: "
        f"pass@1 {_delta(w1280['edit_codet5'], w1280['edit'], 'pass_at_1') - _delta(w1280['codet5_residual'], w1280['control'], 'pass_at_1'):+.3f}, "
        f"pass@32 {_delta(w1280['edit_codet5'], w1280['edit'], 'pass_at_32') - _delta(w1280['codet5_residual'], w1280['control'], 'pass_at_32'):+.3f}.",
        "",
        "## W512 long repeat",
        "",
        *_drm_table([w512[name] for name in ("control64", "se128", "codet5_frozen")]),
        "",
        "## Native CodeT5-small decoder recurrence",
        "",
        "All three arms use the checkpoint's original CodeT5 tokenizer for both input and output.",
        "",
        "| Arm | Canonical exact | Any-view tasks | Exact views | Train loss | Train acc. | Train min | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("source_unmodified", "control", "loop2", "loop3"):
        row = native[name]
        if name == "source_unmodified":
            train_loss = "-"
            train_accuracy = "-"
            train_minutes = "-"
        else:
            train_loss = f"{float(row['train_loss']):.4f}"
            train_accuracy = f"{float(row['train_accuracy_pct']):.2f}%"
            train_minutes = f"{float(row['train_runtime_seconds']) / 60:.2f}"
        lines.append(
            f"| {name} | {row['canonical_exact']}/{row['canonical_total']} | "
            f"{row['task_any_view_exact']}/{row['task_total']} | {row['view_exact']}/{row['view_total']} | "
            f"{train_loss} | {train_accuracy} | {train_minutes} | {int(row['parameter_count']):,} |"
        )
    control_runtime = float(native["control"]["train_runtime_seconds"])
    for name in ("loop2", "loop3"):
        row = native[name]
        speedup = control_runtime / float(row["train_runtime_seconds"])
        parameter_reduction = 1 - int(row["parameter_count"]) / int(native["control"]["parameter_count"])
        lines.append(
            f"- `{name}` versus control: {speedup:.2f}x training throughput by wall time; "
            f"{parameter_reduction:.1%} fewer stored parameters."
        )
    lines.extend(
        [
            "",
            "## Larger original-encoding support encoders",
            "",
            *_drm_table([large_reference, *[large[name] for name in ("codet5_large", "giotto_longt5", "t5gemma2_1b", "nvarc_qwen4b")]]),
            "",
            "CodeT5-large uses legacy CodeT5 serialization/tokenization; Giotto uses its special ARC tokens; T5Gemma2 uses its numeric-character encoding. NVARC Qwen3-4B uses its native chat-grid transcript and 16-token tokenizer, with the last causal state as the task summary. Each is a frozen text conditioning branch feeding a separate DRM decoder.",
            "",
            "The query-label-free prompt audit found no truncation on any of the 24 canonical tasks: "
            + "; ".join(
                f"{name} median {runs['large']['prompt_length_audit']['arms'][name]['median']:g}, "
                f"max {runs['large']['prompt_length_audit']['arms'][name]['max']}/"
                f"{runs['large']['prompt_length_audit']['arms'][name]['max_length']} tokens"
                for name in ("codet5_large", "giotto_longt5", "t5gemma2_1b", "nvarc_qwen4b")
            )
            + ".",
            "",
            "## Provenance",
            "",
        ]
    )
    for name in ("codet5_large", "giotto_longt5", "t5gemma2_1b", "nvarc_qwen4b"):
        lines.insert(
            lines.index("## Provenance") - 1,
            f"- `{name}` minus the matched W1280 control: "
            f"pass@1 {_delta(large[name], w1280['control'], 'pass_at_1'):+.3f}; "
            f"pass@32 {_delta(large[name], w1280['control'], 'pass_at_32'):+.3f}.",
        )
        row = large[name]
        lines.insert(
            lines.index("## Provenance") - 1,
            f"  Parameters: {int(row['total_parameter_count']):,} total; "
            f"{int(row['trainable_parameter_count']):,} trainable; "
            f"{int(row['frozen_encoder_parameter_count']):,} frozen encoder; "
            f"{int(row['support_projection_parameter_count']):,} support projection.",
        )
    for key in ("w1280", "native", "w512", "large"):
        run = runs[key]
        lines.append(
            f"- `{key}`: `{run['root']}`; summary SHA-256 `{run['summary_sha256']}`; "
            f"source-contract SHA-256 `{run['source_contract_sha256']}`."
        )
        if run["summary_repair_manifest"] is not None:
            lines.append(
                f"  Summary repair manifest SHA-256 `{run['summary_repair_manifest_sha256']}`; "
                "the pre-repair summary is retained and hash-validated."
            )
        if run["prompt_length_audit"] is not None:
            lines.append(
                f"  Query-label-free prompt-length audit SHA-256 "
                f"`{run['prompt_length_audit_sha256']}`; all configured limits passed."
            )
    if dataset_provenance is not None:
        lines.extend(
            [
                "",
                f"- Matched DRM dataset tree SHA-256: `{dataset_provenance['drm_tree_sha256']}`.",
                f"- Native CodeT5 dataset manifest SHA-256: `{dataset_provenance['native_manifest_sha256']}`; its challenge, solution, and identifier hashes match the DRM source exactly.",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    runs = {key: _load_run(key, args.runs_root) for key in RUN_NAMES}
    dataset_provenance = _validate_dataset_provenance(runs)
    report = _build_report(runs, dataset_provenance)
    output = {
        "format_version": 1,
        "status": "complete",
        "scope": "target-tuned ARC1 easy24 engineering subset",
        "dataset_provenance": dataset_provenance,
        "runs": {
            key: {
                "root": run["root"],
                "summary_sha256": run["summary_sha256"],
                "source_contract_sha256": run["source_contract_sha256"],
                "summary": run["summary"],
                "program_manifest": run["manifest"],
                "summary_repair_manifest": run["summary_repair_manifest"],
                "prompt_length_audit": run["prompt_length_audit"],
            }
            for key, run in runs.items()
        },
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    _atomic_write(args.output_root / "summary.json", json.dumps(output, indent=2, sort_keys=True) + "\n")
    _atomic_write(args.output_root / "report.md", report)
    _atomic_write(args.output_root / "COMPLETE", "validated all four experiment groups\n")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
