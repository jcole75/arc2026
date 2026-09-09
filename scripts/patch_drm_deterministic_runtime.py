#!/usr/bin/env python3
"""Create a surgical deterministic-TTT overlay for a frozen DRM runtime.

The audited Kaggle code dataset intentionally contains a small, frozen set of
runtime files.  This helper patches only the two files needed for deterministic
full-weight TTT and leaves every other file in that dataset untouched.  The
patch functions are pure and idempotent so another runtime overlay (for
example, bounded-storage cleanup) can compose with them before writing its
own files.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_RUNNER_NAME = "kaggle_drm_runner.py"
DEFAULT_FINETUNE_NAME = "finetune_checkpoint.py"


def _replace_once(source: str, old: str, new: str, *, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(
            f"{label}: expected one marker occurrence, found {count}"
        )
    return source.replace(old, new, 1)


def patch_runner(source: str) -> str:
    """Add deterministic TTT controls to a frozen ``kaggle_drm_runner.py``.

    ``source`` is source text, rather than a path, so callers can compose this
    patch with other surgical source overlays without touching the frozen
    runtime directory.  The result is unchanged when the requested pieces are
    already present.
    """

    if not isinstance(source, str):
        raise TypeError("patch_runner expects source text")
    patched = source

    # Include the policy in every cohort fingerprint.  ``getattr`` keeps the
    # spec compatible with callers that construct a Namespace for older tests.
    if '"deterministic_cuda": bool(' not in patched:
        marker = '            "config_name": args.config_name,\n'
        insertion = (
            '            "config_name": args.config_name,\n'
            '            "deterministic_cuda": bool(\n'
            '                getattr(args, "deterministic_ttt", False)\n'
            "            ),\n"
            '            "deterministic_sdpa_backend": getattr(\n'
            '                args, "deterministic_sdpa_backend", "flash"\n'
            "            ),\n"
        )
        patched = _replace_once(
            patched,
            marker + '            "sampling_mode": args.ttt_sampling_mode,\n',
            insertion + '            "sampling_mode": args.ttt_sampling_mode,\n',
            label="runner cohort fingerprint",
        )

    # Set the cuBLAS contract in the worker environment before the child
    # process starts.  The finetune helper also sets it defensively in-process.
    if "deterministic_ttt = bool" not in patched:
        marker = (
            "    env = _base_worker_env(\n"
            "        root=root,\n"
            "        cohort=cohort,\n"
            "        gpu_index=gpu_index,\n"
            "        compile_enabled=args.compile,\n"
            "    )\n"
            "    # Preserve virtual-environment launcher paths."
        )
        replacement = (
            "    env = _base_worker_env(\n"
            "        root=root,\n"
            "        cohort=cohort,\n"
            "        gpu_index=gpu_index,\n"
            "        compile_enabled=args.compile,\n"
            "    )\n"
            "    deterministic_ttt = bool(\n"
            '        getattr(args, "deterministic_ttt", False)\n'
            "    )\n"
            "    deterministic_sdpa_backend = str(\n"
            '        getattr(args, "deterministic_sdpa_backend", "flash")\n'
            "    )\n"
            "    if deterministic_ttt:\n"
            '        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\n'
            "    # Preserve virtual-environment launcher paths."
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="runner worker environment",
        )

    # Forward the policy to the actual training subprocess.  AIRV remains on
    # the existing evaluation path; this option is specifically for TTT.
    if "if deterministic_ttt:\n                command.extend(" not in patched:
        marker = "            ]\n            if args.ema_snapshot_every > 0:"
        replacement = (
            "            ]\n"
            "            if deterministic_ttt:\n"
            "                command.extend(\n"
            "                    [\n"
            '                        "--deterministic",\n'
            '                        "--deterministic-sdpa-backend",\n'
            "                        deterministic_sdpa_backend,\n"
            "                    ]\n"
            "                )\n"
            "            if args.ema_snapshot_every > 0:"
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="runner TTT command",
        )

    # Parse the environment-backed settings used by the notebook.  Keep the
    # runner default disabled so existing local experiments remain unchanged.
    if '"--deterministic-ttt"' not in patched:
        marker = (
            '    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, '
            'default=_env_flag("DRM_COMPILE", False))\n'
        )
        replacement = (
            '    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, '
            'default=_env_flag("DRM_COMPILE", False))\n'
            "    parser.add_argument(\n"
            '        "--deterministic-ttt",\n'
            "        action=argparse.BooleanOptionalAction,\n"
            '        default=_env_flag("DRM_TTT_DETERMINISTIC", False),\n'
            "        help=(\n"
            '            "Require repeatable CUDA kernels for full-weight TTT and include "\n'
            '            "the policy in cohort cache fingerprints."\n'
            "        ),\n"
            "    )\n"
            "    parser.add_argument(\n"
            '        "--deterministic-sdpa-backend",\n'
            '        choices=("math", "flash"),\n'
            '        default=_env("DRM_TTT_DETERMINISTIC_SDPA_BACKEND", "flash").lower(),\n'
            "        help=(\n"
            '            "SDPA backend for deterministic TTT. Flash preserves the "\n'
            '            "historical forward path and is repeatable under strict mode "\n'
            '            "on the validated runtime."\n'
            "        ),\n"
            "    )\n"
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="runner deterministic parser",
        )

    # Expose the resolved policy at run level for post-run validation.
    if '"ttt_deterministic_cuda": args.deterministic_ttt' not in patched:
        marker = '        "ttt_ema_rate": args.ema_rate,\n'
        replacement = (
            '        "ttt_ema_rate": args.ema_rate,\n'
            '        "ttt_deterministic_cuda": args.deterministic_ttt,\n'
            '        "ttt_deterministic_sdpa_backend": args.deterministic_sdpa_backend,\n'
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="runner report policy",
        )

    return patched


def patch_finetune(source: str) -> str:
    """Add strict deterministic CUDA setup and reporting to fine-tuning source."""

    if not isinstance(source, str):
        raise TypeError("patch_finetune expects source text")
    patched = source

    if "def _enable_deterministic_cuda" not in patched:
        marker = (
            "PAPER_EMA_RATE = 0.999\n"
            "TRAINING_STATE_FORMAT_VERSION = 2\n"
        )
        helper = '''PAPER_EMA_RATE = 0.999
TRAINING_STATE_FORMAT_VERSION = 2


def _enable_deterministic_cuda(*, sdpa_backend: str = "math") -> dict[str, Any]:
    """Select deterministic CUDA kernels for reproducible TTT updates.

    The default SDPA backend may use nondeterministic fused backward kernels.
    Tiny gradient differences are enough to send full-weight ARC adaptation
    down a different trajectory, even when the seed, checkpoint, and batches
    are identical.  Deterministic TTT therefore uses PyTorch's strict
    deterministic-algorithm checks and an explicit SDPA backend.
    """

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if sdpa_backend not in {"math", "flash"}:
        raise ValueError("deterministic SDPA backend must be 'math' or 'flash'")
    torch.backends.cuda.enable_flash_sdp(sdpa_backend == "flash")
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(sdpa_backend == "math")
    return {
        "enabled": True,
        "sdpa_backend": sdpa_backend,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "flash_sdp": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp": bool(
            torch.backends.cuda.mem_efficient_sdp_enabled()
        ),
        "math_sdp": bool(torch.backends.cuda.math_sdp_enabled()),
        "strict_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }
'''
        patched = _replace_once(
            patched,
            marker,
            helper,
            label="finetune deterministic helper",
        )

    if '"--deterministic"' not in patched:
        marker = (
            "    parser.add_argument(\n"
            '        "--record-step-timings",\n'
            "        action=\"store_true\",\n"
            "        help=(\n"
            '            "Record asynchronous CUDA-event durations for every measured "\n'
            '            "optimizer update; intended for short throughput screens."\n'
            "        ),\n"
            "    )\n"
            '    parser.add_argument("--log-every", type=_positive_int, default=25)\n'
        )
        replacement = (
            "    parser.add_argument(\n"
            '        "--record-step-timings",\n'
            '        action="store_true",\n'
            "        help=(\n"
            '            "Record asynchronous CUDA-event durations for every measured "\n'
            '            "optimizer update; intended for short throughput screens."\n'
            "        ),\n"
            "    )\n"
            "    parser.add_argument(\n"
            '        "--deterministic",\n'
            '        action="store_true",\n'
            "        help=(\n"
            '            "Require deterministic CUDA training kernels and configure "\n'
            '            "the selected SDPA backend for reproducible full-weight TTT."\n'
            "        ),\n"
            "    )\n"
            "    parser.add_argument(\n"
            '        "--deterministic-sdpa-backend",\n'
            '        choices=("math", "flash"),\n'
            '        default="math",\n'
            "        help=(\n"
            '            "Attention backend used with --deterministic. Math is the strict "\n'
            '            "fallback; flash retains the historical forward path when its "\n'
            '            "backward is accepted by PyTorch deterministic checks."\n'
            "        ),\n"
            "    )\n"
            '    parser.add_argument("--log-every", type=_positive_int, default=25)\n'
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="finetune deterministic parser",
        )

    if "deterministic_cuda = (" not in patched:
        marker = "    args = _parse_args(argv)\n"
        replacement = (
            "    args = _parse_args(argv)\n"
            "    deterministic_cuda = (\n"
            "        _enable_deterministic_cuda(\n"
            "            sdpa_backend=args.deterministic_sdpa_backend\n"
            "        )\n"
            "        if args.deterministic\n"
            "        else {\n"
            '            "enabled": False,\n'
            "            "
            '"strict_algorithms": bool(\n'
            "                torch.are_deterministic_algorithms_enabled()\n"
            "            ),\n"
            "        }\n"
            "    )\n"
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="finetune deterministic setup",
        )

    if '        "deterministic_cuda": deterministic_cuda,\n' not in patched:
        marker = (
            "    report = {\n"
            "        \"format_version\": REPORT_FORMAT_VERSION,\n"
            "        \"stage\": \"full_weight_ttt\",\n"
        )
        replacement = (
            "    report = {\n"
            "        \"format_version\": REPORT_FORMAT_VERSION,\n"
            "        \"stage\": \"full_weight_ttt\",\n"
            '        "deterministic_cuda": deterministic_cuda,\n'
        )
        patched = _replace_once(
            patched,
            marker,
            replacement,
            label="finetune report policy",
        )

    return patched


def _source_file(path: Path, name: str) -> Path:
    """Resolve a runtime file from either a directory or an explicit path."""

    resolved = path / name if path.is_dir() else path
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="Frozen runtime directory containing both DRM source files.",
    )
    parser.add_argument(
        "--source-runner",
        type=Path,
        help="Explicit source kaggle_drm_runner.py (alternative to --source).",
    )
    parser.add_argument(
        "--source-finetune",
        type=Path,
        help="Explicit source finetune_checkpoint.py (alternative to --source).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory that receives only the two patched runtime files.",
    )
    args = parser.parse_args(argv)
    explicit = args.source_runner is not None or args.source_finetune is not None
    if args.source is not None and explicit:
        parser.error("use --source or --source-runner/--source-finetune, not both")
    if args.source is None and not (
        args.source_runner is not None and args.source_finetune is not None
    ):
        parser.error("provide --source or both --source-runner and --source-finetune")

    if args.source is not None:
        runner_path = _source_file(args.source, DEFAULT_RUNNER_NAME)
        finetune_path = _source_file(args.source, DEFAULT_FINETUNE_NAME)
    else:
        runner_path = _source_file(args.source_runner, DEFAULT_RUNNER_NAME)
        finetune_path = _source_file(args.source_finetune, DEFAULT_FINETUNE_NAME)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / DEFAULT_RUNNER_NAME).write_text(
        patch_runner(runner_path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    (output / DEFAULT_FINETUNE_NAME).write_text(
        patch_finetune(finetune_path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
