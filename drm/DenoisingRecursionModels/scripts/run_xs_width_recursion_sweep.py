#!/usr/bin/env python3
"""Run a resumable extra-small DRM width x learned-recurrence sweep.

The sweep keeps the ID-free 64-channel support encoder fixed and varies only
the recurrent trunk width and ``L_cycles``. Each arm starts from the same RNG
seed, receives the same full-weight TTT budget, and is evaluated on the same
query-blind ARC-AGI-1 task slice.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

# Windows PyTorch wheels do not include the CUDA toolkit needed to compile the
# Adam-atan2 extension. This screen opts into the repository's explicit local
# AdamW fallback; environments with a working Adam-atan2 backend still use it.
os.environ.setdefault("DRM_ALLOW_ADAMW_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydra import compose, initialize_config_dir
import torch
import yaml

from initialize_untrained_support_variants import (
    _atomic_torch_save,
    _atomic_write,
    _checkpoint_payload,
    _plain_value,
)
from pretrain import (
    ADAM_ATAN2_FALLBACK,
    create_dataloader,
    create_model,
    load_synced_config,
)


DEFAULT_WIDTHS = (16, 32, 64, 128, 192, 256)
DEFAULT_RECURSIONS = (4, 8, 12, 16, 20)
FORMAT_VERSION = 1
CONFIG_DIR = ROOT / "configs"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _ema_rate(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed < 1.0:
        raise argparse.ArgumentTypeError("must be in [0, 1)")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=ROOT / "data" / "arc1_smallest20_aug4",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT / "checkpoints" / "arc1_smallest20_xs_sources_seed42",
    )
    parser.add_argument(
        "--adapt-root",
        type=Path,
        default=ROOT / "checkpoints" / "arc1_smallest20_xs_screen_seed42",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "results" / "arc1_smallest20_xs_screen_seed42",
    )
    parser.add_argument(
        "--config-name",
        default="cfg_local_arc1_smallest20_xs_support_eval",
    )
    parser.add_argument("--widths", nargs="+", type=_positive_int, default=DEFAULT_WIDTHS)
    parser.add_argument(
        "--recursions",
        nargs="+",
        type=_positive_int,
        default=DEFAULT_RECURSIONS,
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Run only a named arm such as w64_r12; may be repeated.",
    )
    parser.add_argument("--limit", type=_positive_int, default=None)
    parser.add_argument("--steps", type=_positive_int, default=100)
    parser.add_argument(
        "--compute-match-summary",
        type=Path,
        default=None,
        help=(
            "Derive per-arm step counts from measured training seconds in a "
            "completed sweep summary."
        ),
    )
    parser.add_argument(
        "--compute-target-seconds",
        type=_positive_float,
        default=None,
        help="Target training-loop wall time per arm when compute matching.",
    )
    parser.add_argument("--compute-min-steps", type=_positive_int, default=25)
    parser.add_argument("--compute-max-steps", type=_positive_int, default=2000)
    parser.add_argument("--adapt-epochs", type=_positive_int, default=2000)
    parser.add_argument("--batch-size", type=_positive_int, default=16)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=16)
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument("--ema-rate", type=_ema_rate, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args(argv)


def _head_count(width: int) -> int:
    """Keep approximately 16-wide heads until the eight-head cap."""
    return max(1, min(8, width // 16))


def _arm_name(width: int, recursions: int) -> str:
    return f"w{width}_r{recursions}"


def _arm_specs(args: argparse.Namespace) -> list[tuple[int, int]]:
    specs = [
        (width, recursions)
        for width in args.widths
        for recursions in args.recursions
    ]
    if args.only:
        requested = set(args.only)
        known = {_arm_name(*spec) for spec in specs}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"unknown --only arms: {', '.join(unknown)}")
        specs = [spec for spec in specs if _arm_name(*spec) in requested]
    if args.limit is not None:
        specs = specs[: args.limit]
    return specs


def _load_compute_step_plan(
    args: argparse.Namespace,
    specs: Iterable[tuple[int, int]],
) -> dict[str, int]:
    if args.compute_match_summary is None:
        if args.compute_target_seconds is not None:
            raise ValueError(
                "--compute-target-seconds requires --compute-match-summary"
            )
        return {}
    if args.compute_target_seconds is None:
        raise ValueError(
            "--compute-match-summary requires --compute-target-seconds"
        )
    if args.compute_min_steps > args.compute_max_steps:
        raise ValueError("--compute-min-steps cannot exceed --compute-max-steps")

    source = _load_json(args.compute_match_summary)
    source_rows = {row["arm"]: row for row in source.get("rows", [])}
    plan: dict[str, int] = {}
    for width, recursions in specs:
        arm = _arm_name(width, recursions)
        if arm not in source_rows:
            raise ValueError(f"compute-match source has no completed row for {arm}")
        row = source_rows[arm]
        measured_steps = int(row["ttt_steps"])
        measured_seconds = float(row["ttt_seconds"])
        if measured_steps <= 0 or measured_seconds <= 0:
            raise ValueError(f"invalid compute timing for {arm}: {row}")
        estimated_steps = round(
            args.compute_target_seconds * measured_steps / measured_seconds
        )
        plan[arm] = max(
            args.compute_min_steps,
            min(args.compute_max_steps, estimated_steps),
        )
    return plan


def _arm_steps(args: argparse.Namespace, *, width: int, recursions: int) -> int:
    return args.step_plan.get(_arm_name(width, recursions), args.steps)


def _compose_arm_config(
    args: argparse.Namespace,
    *,
    width: int,
    recursions: int,
):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        hydra_config = compose(
            config_name=args.config_name,
            overrides=[
                f"arch.hidden_size={width}",
                f"arch.num_heads={_head_count(width)}",
                f"arch.L_cycles={recursions}",
                f"global_batch_size={args.batch_size}",
                f"seed={args.seed}",
                "load_checkpoint=null",
                "checkpoint_path=null",
                "run_name=null",
            ],
        )
    data_path = str(args.data_path.resolve())
    hydra_config.data_paths = [data_path]
    hydra_config.data_paths_test = [data_path]
    return load_synced_config(hydra_config, rank=0, world_size=1)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _validate_source(path: Path, *, width: int, recursions: int, seed: int) -> bool:
    if not path.is_file():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=False)
    arch = payload.get("config", {}).get("arch", {})
    initialization = payload.get("initialization", {})
    return bool(
        payload.get("stage") == "untrained_support_variant_initialization"
        and int(payload.get("step", -1)) == 0
        and int(arch.get("hidden_size", -1)) == width
        and int(arch.get("L_cycles", -1)) == recursions
        and int(arch.get("puzzle_emb_ndim", -1)) == 0
        and bool(arch.get("support_context"))
        and int(initialization.get("seed", -1)) == seed
    )


def _initialize_sources(
    args: argparse.Namespace,
    specs: Iterable[tuple[int, int]],
) -> dict[str, Any]:
    args.source_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.source_root / "initialization_manifest.json"
    manifest = (
        _load_json(manifest_path)
        if manifest_path.is_file()
        else {
            "format_version": FORMAT_VERSION,
            "experiment": "extra_small_support_width_recursion_sweep",
            "seed": args.seed,
            "data_path": str(args.data_path.resolve()),
            "fixed_support_encoder_channels": 64,
            "variants": {},
        }
    )

    for width, recursions in specs:
        arm = _arm_name(width, recursions)
        directory = args.source_root / arm
        checkpoint = directory / "step_0"
        if _validate_source(
            checkpoint,
            width=width,
            recursions=recursions,
            seed=args.seed,
        ):
            print(f"[xs-sweep] source reuse arm={arm} checkpoint={checkpoint}", flush=True)
            continue

        if directory.exists():
            raise FileExistsError(
                f"invalid source directory already exists for {arm}: {directory}"
            )
        config = _compose_arm_config(
            args,
            width=width,
            recursions=recursions,
        )
        if int(config.arch.puzzle_emb_ndim) != 0 or not config.support_context:
            raise ValueError(f"{arm} is not using the ID-free support encoder")

        loader, metadata = create_dataloader(
            config,
            split="train",
            rank=0,
            world_size=1,
            test_set_mode=False,
            epochs_per_iter=1,
            global_batch_size=args.batch_size,
        )
        del loader
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model, optimizers, _optimizer_lrs, _source = create_model(
            config,
            metadata,
            rank=0,
            world_size=1,
        )
        state = model.state_dict()
        state_keys = list(state)
        payload = _checkpoint_payload(
            model_state_dict=state,
            config=config,
            name=arm,
            config_name=args.config_name,
            seed=args.seed,
            copied_keys=state_keys,
            baseline_name=arm,
        )
        payload["initialization"].update(
            {
                "width": width,
                "learned_recursions": recursions,
                "num_heads": _head_count(width),
                "support_encoder_channels": 64,
            }
        )
        _atomic_torch_save(payload, checkpoint)
        _atomic_write(
            directory / "all_config.yaml",
            yaml.safe_dump(_plain_value(config.model_dump()), sort_keys=True),
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        manifest["variants"][arm] = {
            "checkpoint": str(checkpoint.resolve()),
            "dense_parameters": parameter_count,
            "width": width,
            "learned_recursions": recursions,
            "num_heads": _head_count(width),
        }
        _write_json(manifest_path, manifest)
        print(
            f"[xs-sweep] source initialized arm={arm} params={parameter_count:,}",
            flush=True,
        )
        del model, optimizers, state, payload
        torch.cuda.empty_cache()

    return manifest


def _hydra_overrides(
    args: argparse.Namespace,
    *,
    width: int,
    recursions: int,
) -> list[str]:
    return [
        f"global_batch_size={args.batch_size}",
        f"seed={args.seed}",
        f"arch.hidden_size={width}",
        f"arch.num_heads={_head_count(width)}",
        f"arch.L_cycles={recursions}",
    ]


def _run_logged(command: list[str], *, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _metric(metrics: dict[str, Any], key: str) -> float:
    value = metrics.get(key)
    return float(value) if value is not None else float("nan")


def _completed_row(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    *,
    width: int,
    recursions: int,
) -> dict[str, Any] | None:
    arm = _arm_name(width, recursions)
    steps = _arm_steps(args, width=width, recursions=recursions)
    adapt_dir = args.adapt_root / arm
    checkpoint = adapt_dir / f"step_{steps}"
    report_path = adapt_dir / "finetune_report.json"
    metrics_path = args.result_root / arm / f"step_{steps}" / "metrics.json"
    if not (checkpoint.is_file() and report_path.is_file() and metrics_path.is_file()):
        return None
    report = _load_json(report_path)
    evaluation = _load_json(metrics_path)
    if Path(evaluation["checkpoint"]).resolve() != checkpoint.resolve():
        return None
    adaptation = report["adaptation"]
    if int(adaptation["optimizer_steps"]) != steps:
        return None
    metrics = evaluation["metrics"]
    return {
        "arm": arm,
        "width": width,
        "learned_recursions": recursions,
        "num_heads": _head_count(width),
        "dense_parameters": manifest["variants"][arm]["dense_parameters"],
        "ttt_steps": steps,
        "ttt_batch_size": args.batch_size,
        "ema_rate": args.ema_rate,
        "ttt_seconds": report["runtime_seconds"][
            "training_loop_including_interval_saves"
        ],
        "ttt_peak_allocated_gib": report["memory"].get(
            "cuda_peak_allocated_gib"
        ),
        "eval_seconds": evaluation["benchmark"]["evaluation_seconds"],
        "eval_peak_allocated_gib": evaluation["benchmark"].get(
            "cuda_peak_allocated_gib"
        ),
        "pass_at_1": _metric(metrics, "ARC/arc1_smallest20/pass@1"),
        "pass_at_2": _metric(metrics, "ARC/arc1_smallest20/pass@2"),
        "pass_at_4": _metric(metrics, "ARC/arc1_smallest20/pass@4"),
        "cell_accuracy": float(metrics["all"]["accuracy"]),
        "metrics_path": str(metrics_path.resolve()),
        "checkpoint": str(checkpoint.resolve()),
    }


def _write_summary(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    specs: Iterable[tuple[int, int]],
    failures: dict[str, str],
) -> dict[str, Any]:
    rows = [
        row
        for width, recursions in specs
        if (
            row := _completed_row(
                args,
                manifest,
                width=width,
                recursions=recursions,
            )
        )
        is not None
    ]
    ranking = sorted(
        rows,
        key=lambda row: (
            row["pass_at_4"],
            row["pass_at_2"],
            row["pass_at_1"],
            row["cell_accuracy"],
            -row["dense_parameters"],
            -row["ttt_seconds"],
        ),
        reverse=True,
    )
    summary = {
        "format_version": FORMAT_VERSION,
        "experiment": "extra_small_support_width_recursion_sweep",
        "selection": (
            "20 smallest query-solution-blind ARC-AGI-1 training tasks"
        ),
        "fixed": {
            "support_encoder_channels": 64,
            "H_cycles": 3,
            "L_layers": 2,
            "seed": args.seed,
            "ttt_steps": (
                "per-arm compute matched" if args.step_plan else args.steps
            ),
            "ttt_batch_size": args.batch_size,
            "ema_rate": args.ema_rate,
            "optimizer": (
                "torch.optim.AdamW (explicit local fallback)"
                if ADAM_ATAN2_FALLBACK
                else "AdamATan2"
            ),
        },
        "compute_match": (
            {
                "source_summary": str(args.compute_match_summary),
                "target_training_seconds_per_arm": args.compute_target_seconds,
                "min_steps": args.compute_min_steps,
                "max_steps": args.compute_max_steps,
                "step_plan": args.step_plan,
            }
            if args.step_plan
            else None
        ),
        "rows": rows,
        "ranking": [row["arm"] for row in ranking],
        "failures": failures,
    }
    args.result_root.mkdir(parents=True, exist_ok=True)
    _write_json(args.result_root / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    args.data_path = args.data_path.resolve()
    args.source_root = args.source_root.resolve()
    args.adapt_root = args.adapt_root.resolve()
    args.result_root = args.result_root.resolve()
    if args.compute_match_summary is not None:
        args.compute_match_summary = args.compute_match_summary.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("the extra-small DRM sweep requires a CUDA device")
    if not (args.data_path / "train" / "dataset.json").is_file():
        raise FileNotFoundError(args.data_path / "train" / "dataset.json")
    specs = _arm_specs(args)
    if not specs:
        raise ValueError("the selected sweep contains no arms")
    args.step_plan = _load_compute_step_plan(args, specs)
    if args.step_plan:
        print(
            "[xs-sweep] compute-matched step plan "
            + json.dumps(args.step_plan, sort_keys=True),
            flush=True,
        )

    os.environ["DISABLE_COMPILE"] = "1"
    manifest = _initialize_sources(args, specs)
    if args.initialize_only:
        return 0

    args.adapt_root.mkdir(parents=True, exist_ok=True)
    args.result_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "DISABLE_COMPILE": "1",
            "PYTHONPATH": str(ROOT),
            "PYTHONUNBUFFERED": "1",
            "DRM_ALLOW_ADAMW_FALLBACK": "1",
        }
    )
    failures: dict[str, str] = {}
    for width, recursions in specs:
        arm = _arm_name(width, recursions)
        steps = _arm_steps(args, width=width, recursions=recursions)
        existing = _completed_row(
            args,
            manifest,
            width=width,
            recursions=recursions,
        )
        if existing is not None:
            print(f"[xs-sweep] arm={arm} already complete", flush=True)
            continue

        source = args.source_root / arm / "step_0"
        adapt_dir = args.adapt_root / arm
        checkpoint = adapt_dir / f"step_{steps}"
        report = adapt_dir / "finetune_report.json"
        try:
            if not (checkpoint.is_file() and report.is_file()):
                if adapt_dir.exists() and any(adapt_dir.iterdir()):
                    raise FileExistsError(
                        f"partial adaptation exists; inspect or resume it: {adapt_dir}"
                    )
                print(
                    f"[xs-sweep] train arm={arm} width={width} "
                    f"recursions={recursions} steps={steps}",
                    flush=True,
                )
                train_command = [
                    sys.executable,
                    str(ROOT / "finetune_checkpoint.py"),
                    "--config-path",
                    str(CONFIG_DIR),
                    "--config-name",
                    args.config_name,
                    "--checkpoint",
                    str(source),
                    "--data-path",
                    str(args.data_path),
                    "--output-dir",
                    str(adapt_dir),
                    "--adapt-epochs",
                    str(args.adapt_epochs),
                    "--max-steps",
                    str(steps),
                    "--log-every",
                    str(args.log_every),
                    "--checkpoint-every",
                    str(steps + 1),
                    "--ema-rate",
                    str(args.ema_rate),
                    *_hydra_overrides(
                        args,
                        width=width,
                        recursions=recursions,
                    ),
                ]
                _run_logged(
                    train_command,
                    log_path=args.result_root / arm / "train.log",
                    env=env,
                )

            if args.skip_eval:
                continue
            metrics_path = (
                args.result_root / arm / f"step_{steps}" / "metrics.json"
            )
            if not metrics_path.is_file():
                print(f"[xs-sweep] evaluate arm={arm}", flush=True)
                eval_command = [
                    sys.executable,
                    str(ROOT / "evaluate_checkpoint.py"),
                    "--config-path",
                    str(CONFIG_DIR),
                    "--config-name",
                    args.config_name,
                    "--checkpoint",
                    str(checkpoint),
                    "--output-dir",
                    str(args.result_root / arm),
                    "--step",
                    str(steps),
                    f"global_batch_size={args.eval_batch_size}",
                    f"data_paths=[{args.data_path.as_posix()}]",
                    f"data_paths_test=[{args.data_path.as_posix()}]",
                    f"seed={args.seed}",
                    f"arch.hidden_size={width}",
                    f"arch.num_heads={_head_count(width)}",
                    f"arch.L_cycles={recursions}",
                ]
                _run_logged(
                    eval_command,
                    log_path=args.result_root / arm / "eval.log",
                    env=env,
                )
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            failures[arm] = f"{type(exc).__name__}: {exc}"
            print(f"[xs-sweep] FAILED arm={arm}: {failures[arm]}", flush=True)
        finally:
            _write_summary(args, manifest, specs, failures)

    summary = _write_summary(args, manifest, specs, failures)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
