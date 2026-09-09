"""Create a hash-guarded retention overlay for the published DRM runner."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


FROZEN_RUNNER = Path(
    "/media/jcole75/8T/arc2026-runs/drm569_local_reproduction_20260904/runtime/kaggle_drm_runner.py"
)
FROZEN_RUNNER_SHA256 = (
    "e57b88e977b679710b6ae5082173c81494c44f5e7b78675631cba40db877b6cd"
)
ROOT = Path(__file__).resolve().parents[1]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patch_runner(source: str) -> str:
    """Patch one exact archived runner source, failing closed on drift."""
    replacements = (
        (
            "from dataset.build_arc_submission_dataset import build_submission_dataset\n",
            "from dataset.build_arc_submission_dataset import build_submission_dataset\n"
            "from drm_runtime_retention import cleanup_completed_cohort_storage\n",
        ),
        (
            '    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, '
            'default=_env_flag("DRM_RESUME", True))\n',
            '    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, '
            'default=_env_flag("DRM_RESUME", True))\n'
            "    parser.add_argument(\n"
            '        "--cleanup-completed-cohorts",\n'
            "        action=argparse.BooleanOptionalAction,\n"
            '        default=_env_flag("DRM_CLEANUP_COMPLETED_COHORTS", False),\n'
            "        help=(\n"
            '            "After a cohort submission and run report are atomically committed, "\n'
            '            "remove generated data arrays, checkpoints, and cache payloads. "\n'
            '            "Disabled by default for local runs; enable on Kaggle."\n'
            "        ),\n"
            "    )\n",
        ),
        (
            '        "solutions_path": str(solutions_path) if solutions_path is not None else None,\n'
            '        "started_unix": started_wall,\n',
            '        "solutions_path": str(solutions_path) if solutions_path is not None else None,\n'
            '        "cleanup_completed_cohorts": bool(args.cleanup_completed_cohorts),\n'
            '        "started_unix": started_wall,\n',
        ),
        (
            '        root / "kaggle_drm_runner.py",\n'
            '        root / "pretrain.py",\n',
            '        root / "kaggle_drm_runner.py",\n'
            '        root / "drm_runtime_retention.py",\n'
            '        root / "pretrain.py",\n',
        ),
        (
            'def _protocol_label(group_size: int, task_count: int) -> str:\n',
            'def _cleanup_cohort_after_commit(\n'
            '    cohort: Cohort,\n'
            '    details: Mapping[str, Any],\n'
            '    *,\n'
            '    enabled: bool,\n'
            ') -> dict[str, Any]:\n'
            '    """Best-effort reclaim of a committed cohort\'s disposable artifacts."""\n'
            '    status = details.get("status")\n'
            '    try:\n'
            '        result = cleanup_completed_cohort_storage(\n'
            '            cohort.root,\n'
            '            status=str(status) if status is not None else "",\n'
            '            enabled=enabled,\n'
            '        )\n'
            '    except Exception as exc:  # cleanup must not turn a valid result into a failure\n'
            '        result = {\n'
            '            "status": "error",\n'
            '            "cohort_root": str(cohort.root),\n'
            '            "cohort_status": status,\n'
            '            "removed_file_count": 0,\n'
            '            "removed_bytes": 0,\n'
            '            "error": f"{type(exc).__name__}: {exc}",\n'
            '        }\n'
            '        print(\n'
            '            f"[{cohort.label}] storage cleanup failed without invalidating "\n'
            '            f"the committed submission: {type(exc).__name__}: {exc}",\n'
            '            flush=True,\n'
            '        )\n'
            '    else:\n'
            '        if result.get("status") == "cleaned":\n'
            '            print(\n'
            '                f"[{cohort.label}] reclaimed "\n'
            '                f"{result.get(\'removed_bytes\', 0)} bytes of disposable storage",\n'
            '                flush=True,\n'
            '            )\n'
            '        elif result.get("status") == "error":\n'
            '            print(\n'
            '                f"[{cohort.label}] storage cleanup encountered "\n'
            '                f"{len(result.get(\'errors\', []))} error(s); committed result preserved",\n'
            '                flush=True,\n'
            '            )\n'
            '    return result\n'
            '\n\n'
            'def _protocol_label(group_size: int, task_count: int) -> str:\n',
        ),
        (
            '                    _atomic_write_json(report_path, run_report)\n'
            '                    completed_so_far = [\n',
            '                    _atomic_write_json(report_path, run_report)\n'
            '                    cleanup_result = _cleanup_cohort_after_commit(\n'
            '                        cohort, details, enabled=args.cleanup_completed_cohorts\n'
            '                    )\n'
            '                    run_report["cohorts"][cohort.label]["storage_cleanup"] = (\n'
            '                        cleanup_result\n'
            '                    )\n'
            '                    _atomic_write_json(report_path, run_report)\n'
            '                    completed_so_far = [\n',
        ),
    )
    for old, new in replacements:
        occurrences = source.count(old)
        if occurrences != 1:
            raise ValueError(
                f"archived runner patch anchor occurred {occurrences} times; "
                "refusing an ambiguous overlay"
            )
        source = source.replace(old, new, 1)
    compile(source, "kaggle_drm_runner.py", "exec")
    return source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FROZEN_RUNNER)
    parser.add_argument(
        "--destination",
        type=Path,
        default=ROOT / "dist/drm-verified-runtime-20260907/kaggle_drm_runner.py",
    )
    args = parser.parse_args(argv)
    source_bytes = args.source.read_bytes()
    source_sha256 = _sha256(source_bytes)
    if source_sha256 != FROZEN_RUNNER_SHA256:
        raise ValueError(
            f"frozen runner hash mismatch: expected {FROZEN_RUNNER_SHA256}, "
            f"got {source_sha256}"
        )
    patched = patch_runner(source_bytes.decode("utf-8"))
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(patched, encoding="utf-8")
    print(args.destination)
    print(f"original_sha256={source_sha256}")
    print(f"patched_sha256={_sha256(patched.encode('utf-8'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
