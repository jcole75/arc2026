#!/usr/bin/env python3
"""Generate pretraining data from the RE-ARC dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


try:
    from modules.rearc_pretraining import build_rearc_pretrain_records
except ModuleNotFoundError:  # pragma: no cover - script mode fallback
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    from modules.rearc_pretraining import build_rearc_pretrain_records


REPO_ROOT = Path(__file__).resolve().parents[1]


def _truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create prompt/answer rows from RE-ARC datasets.")
    parser.add_argument(
        "-o",
        "--output",
        default=str(REPO_ROOT / "data" / "rearc_pretraining.csv"),
        help="Output file path (csv/json/jsonl).",
    )
    parser.add_argument("--repo-path", help="Override path to the re-arc-2 repository.")
    parser.add_argument("--include", help="Comma-separated dataset names to include.")
    parser.add_argument("--exclude", help="Comma-separated dataset names to exclude.")
    parser.add_argument("--limit", type=int, help="Maximum number of puzzles to expand.")
    parser.add_argument("--record-limit", type=int, help="Maximum number of prompt/answer rows to keep after cleanup.")
    parser.add_argument("--seed", type=int, help="Random seed for shuffling in the RE-ARC loader.")
    parser.add_argument(
        "--shuffle", dest="shuffle", action="store_true", help="Shuffle puzzles before expansion (default)."
    )
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", help="Disable shuffling.")
    parser.set_defaults(shuffle=True)
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of passes through the RE-ARC loader (set 0 to repeat until limit).",
    )
    parser.add_argument("--use-generators", action="store_true", help="Enable RE-ARC puzzle generators when available.")
    parser.add_argument("--augment", action="store_true", help="Enable RE-ARC augmentations.")
    parser.add_argument(
        "--train-only", action="store_true", help="Use training examples to create both train/test splits."
    )
    parser.add_argument("--max-examples-per-puzzle", type=int, default=4, help="Cap examples per puzzle when sampling.")
    parser.add_argument(
        "--min-examples-per-puzzle", type=int, default=2, help="Minimum examples per puzzle when sampling."
    )
    return parser.parse_args()


def _write_output(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in (".jsonl", ".ndjson"):
        df.to_json(path, orient="records", lines=True)
    elif suffix == ".json":
        df.to_json(path, orient="records")
    else:
        raise ValueError(f"Unsupported output format: {suffix}. Use .csv, .json, .jsonl, or .ndjson")


def main() -> None:
    args = _parse_args()
    if args.include and args.exclude:
        raise ValueError("Cannot use --include and --exclude together. Choose one.")

    records = build_rearc_pretrain_records(
        include=args.include,
        exclude=args.exclude,
        repo_path=args.repo_path,
        shuffle=args.shuffle,
        use_generators=_truthy(args.use_generators),
        augment=_truthy(args.augment),
        seed=args.seed,
        limit=args.limit,
        max_examples_per_puzzle=max(1, args.max_examples_per_puzzle),
        min_examples_per_puzzle=max(1, args.min_examples_per_puzzle),
        train_only=_truthy(args.train_only),
        epochs=(None if args.epochs is None or args.epochs <= 0 else args.epochs),
    )
    if not records:
        print("No RE-ARC records generated. Check your include/exclude filters.")
        return

    df = pd.DataFrame.from_records(records)
    if "prompt" not in df.columns or "correct_answer" not in df.columns:
        raise ValueError("Generated data missing required columns 'prompt' and 'correct_answer'")

    df = df[["prompt", "correct_answer", "task_id", "test_index"]]
    before = len(df)
    df = df.dropna().drop_duplicates()
    if args.record_limit and args.record_limit > 0:
        df = df.head(args.record_limit)
    after = len(df)
    if after < before:
        print(f"Filtered/cleaned rows: {before} -> {after}")

    if after == 0:
        print("Dataset is empty after cleanup; nothing saved.")
        return

    output_path = Path(args.output)
    _write_output(df[["prompt", "correct_answer"]], output_path)
    print(f"Wrote {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
