#!/usr/bin/env python3
"""Run no-write baseline and localized active-token write interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
DEFAULT_CALLS = (0, 7, 14)
DEFAULT_MICROSTEPS = (0, 1)
DEFAULT_TOKENS = (0, 1, 2, 3)


def _csv_ints(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or any(item < 0 for item in result):
        raise argparse.ArgumentTypeError("expected comma-separated nonnegative integers")
    return result


def _parse_sites(value: str) -> tuple[tuple[int, int, int], ...]:
    sites = []
    for item in value.split(","):
        call, microstep, token = (int(part) for part in item.split(":"))
        if min(call, microstep, token) < 0:
            raise argparse.ArgumentTypeError("oracle sites must be nonnegative")
        sites.append((call, microstep, token))
    if not sites:
        raise argparse.ArgumentTypeError("at least one oracle site is required")
    return tuple(sites)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _evaluation_path(root: Path, name: str, step: int) -> Path:
    return root / name / f"step_{step}" / "metrics.json"


def _run_evaluation(
    *,
    checkpoint: Path,
    data_path: Path,
    output_root: Path,
    name: str,
    config_name: str,
    step: int,
    eval_seed: int,
    batch_size: int,
    max_eval_batches: int | None,
    site: tuple[int, int, int] | None,
) -> None:
    metrics_path = _evaluation_path(output_root, name, step)
    if metrics_path.is_file():
        print(f"[oracle] reuse {name}: {metrics_path}", flush=True)
        return
    destination = output_root / name
    destination.mkdir(parents=True, exist_ok=True)
    data_value = data_path.as_posix()
    command = [
        sys.executable,
        "evaluate_checkpoint.py",
        "--config-name",
        config_name,
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(destination),
        "--split",
        "test",
        "--step",
        str(step),
        f"data_paths=['{data_value}']",
        f"data_paths_test=['{data_value}']",
        f"global_batch_size={batch_size}",
        f"eval_seed={eval_seed}",
        "eval_save_outputs=[per_example_lm_loss,per_example_cell_accuracy,puzzle_identifiers]",
    ]
    if max_eval_batches is not None:
        command.append(f"max_eval_batches={max_eval_batches}")
    if site is None:
        command.append("arch.routed_loop_controller_active_token_forced_opcode=3")
    else:
        call, microstep, token = site
        command.extend(
            [
                f"arch.routed_loop_controller_active_token_oracle_write_call={call}",
                f"arch.routed_loop_controller_active_token_oracle_write_microstep={microstep}",
                f"arch.routed_loop_controller_active_token_oracle_write_token={token}",
            ]
        )
    print(f"[oracle] evaluate {name}", flush=True)
    subprocess.run(command, cwd=MODEL_ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--config-name",
        default="cfg_local_arc1_smallest20_support_w256_active_token_router_eval",
    )
    parser.add_argument("--step", type=int, default=250)
    parser.add_argument("--eval-seed", type=int, default=4242)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=3,
        help="Evaluation-batch cap; use 0 for the complete cohort",
    )
    parser.add_argument("--calls", type=_csv_ints, default=DEFAULT_CALLS)
    parser.add_argument("--microsteps", type=_csv_ints, default=DEFAULT_MICROSTEPS)
    parser.add_argument("--tokens", type=_csv_ints, default=DEFAULT_TOKENS)
    parser.add_argument("--sites", type=_parse_sites)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("write-oracle execution requires --authorized")
    if args.step <= 0 or args.batch_size <= 0:
        raise SystemExit("step and batch size must be positive")
    if args.max_eval_batches < 0:
        raise SystemExit("max eval batches must be nonnegative")
    max_eval_batches = (
        None if args.max_eval_batches == 0 else args.max_eval_batches
    )
    checkpoint = args.checkpoint.resolve()
    data_path = args.data_path.resolve()
    output_root = args.output_root.resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint is missing: {checkpoint}")
    if not data_path.is_dir():
        raise SystemExit(f"data path is missing: {data_path}")
    sites = args.sites or tuple(
        (call, microstep, token)
        for call in args.calls
        for microstep in args.microsteps
        for token in args.tokens
    )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "oracle_manifest.json"
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "conversation-level conservative write-oracle Go",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "data_path": str(data_path),
        "identifiers_sha256": _sha256(data_path / "identifiers.json"),
        "config_name": args.config_name,
        "step": args.step,
        "eval_seed": args.eval_seed,
        "batch_size": args.batch_size,
        "max_eval_batches": max_eval_batches,
        "sites": [
            {"call": call, "microstep": microstep, "token": token}
            for call, microstep, token in sites
        ],
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): _sha256(path)
            for path in (
                MODEL_ROOT / "models" / "active_token_workspace.py",
                MODEL_ROOT / "models" / "routed_loop_controller.py",
                MODEL_ROOT / "models" / "recursive_reasoning" / "rm.py",
                MODEL_ROOT / "models" / "losses.py",
                MODEL_ROOT / "scripts" / "run_active_token_write_oracle.py",
                MODEL_ROOT / "scripts" / "analyze_active_token_write_oracle.py",
                REPO_ROOT
                / "drm"
                / "experiments_to_do"
                / "conservative_write_oracle_program.md",
            )
        },
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        comparable = {key: value for key, value in manifest.items() if key != "created_at_utc"}
        prior = {key: value for key, value in existing.items() if key != "created_at_utc"}
        if comparable != prior:
            raise SystemExit(
                f"oracle manifest mismatch in nonempty output root: {manifest_path}"
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    _run_evaluation(
        checkpoint=checkpoint,
        data_path=data_path,
        output_root=output_root,
        name="no_write",
        config_name=args.config_name,
        step=args.step,
        eval_seed=args.eval_seed,
        batch_size=args.batch_size,
        max_eval_batches=max_eval_batches,
        site=None,
    )
    for call, microstep, token in sites:
        _run_evaluation(
            checkpoint=checkpoint,
            data_path=data_path,
            output_root=output_root,
            name=f"write_c{call}_m{microstep}_t{token}",
            config_name=args.config_name,
            step=args.step,
            eval_seed=args.eval_seed,
            batch_size=args.batch_size,
            max_eval_batches=max_eval_batches,
            site=(call, microstep, token),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
