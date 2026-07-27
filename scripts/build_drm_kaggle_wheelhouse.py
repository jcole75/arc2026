#!/usr/bin/env python3
"""Download the small DRM runtime dependency set for an offline Kaggle run."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REQUIREMENTS = (
    PROJECT_ROOT / "drm" / "DenoisingRecursionModels" / "requirements-kaggle.txt"
)
DEFAULT_OUTPUT = Path("/tmp/arc2026-drm-wheelhouse")
PURE_PYTHON_WHEEL_SEEDS = ("antlr4-python3-runtime==4.9.3",)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requirements", type=Path, default=DEFAULT_REQUIREMENTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--allow-source",
        action="store_true",
        help="Allow source distributions when a binary wheel is unavailable.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    requirements = args.requirements.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not requirements.is_file():
        raise FileNotFoundError(requirements)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.allow_source:
        # OmegaConf 2.3 pins antlr4-python3-runtime to 4.9.*, whose PyPI
        # release is source-only. Build that small, pure-Python dependency
        # explicitly so the payload consumed by Kaggle remains wheel-only.
        for requirement in PURE_PYTHON_WHEEL_SEEDS:
            seed_command = [
                args.python,
                "-m",
                "pip",
                "wheel",
                "--wheel-dir",
                str(output_dir),
                "--no-deps",
                requirement,
            ]
            print("+", " ".join(seed_command), flush=True)
            subprocess.run(seed_command, check=True)
    command = [
        args.python,
        "-m",
        "pip",
        "download",
        "--dest",
        str(output_dir),
        "--find-links",
        str(output_dir),
    ]
    if not args.allow_source:
        command.append("--only-binary=:all:")
    command.extend(["--requirement", str(requirements)])
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    wheels = sorted(output_dir.glob("*.whl"))
    if not wheels:
        raise RuntimeError(f"pip produced no wheels in {output_dir}")
    print(
        f"DRM wheelhouse ready: {output_dir} ({len(wheels)} wheels). "
        "Build it with the same Python major/minor as the target Kaggle image.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
