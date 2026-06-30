#!/usr/bin/env python3
"""Build the extra T5Gemma-style mixture shard for NVARC NeMo SFT.

The NeMo runner expects a chat dataset with ``puzzle_name`` and ``messages``.
The current T5Gemma long-mix loader emits prompt/answer records, so this script
materializes those records as single-turn user/assistant chat rows that can be
concatenated with the original public NVARC augmented datasets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

from datasets import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.grid_utils import grid_to_nvarc_string, is_grid, prompt_to_arc_task  # noqa: E402
from src.modules.hf_pretraining import load_hf_pretraining_records  # noqa: E402


BROKEN_NVARC_TRAIN_ROWS = 3_255_481
DEFAULT_FINAL_MIX_FRACTION = 0.10
DEFAULT_SEED = 20260630

DEFAULT_T5GEMMA_MIX = {
    "sources": [
        {
            "name": "arc_agi_mega",
            "weight": 0.70,
            "dataset_name": "mindware/arc-agi-mega",
            "split": "train",
            "arc_source": "arc_json",
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": DEFAULT_SEED,
            "apply_augs": False,
            "variants_per_task": 1,
            "train_pairs_as_tests": True,
            "support_pair_mode": "original",
            "support_pack_policy": "anchor_then_left_trunc",
            "max_support_pairs": -1,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
            "support_reorders_per_holdout": 1,
            "prompt_format": "digits_holdout",
            "non_arc_fraction": 0.0,
        },
        {
            "name": "nvarc_arc_gen_v2_addon",
            "weight": 0.05,
            "dataset_name": "mindware/nvarc-arc-gen-v2-addon",
            "split": "train",
            "arc_source": "nvarc_messages",
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": DEFAULT_SEED + 101,
            "support_pair_mode": "original",
            "support_pack_policy": "anchor_then_left_trunc",
            "max_support_pairs": -1,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
            "support_reorders_per_holdout": 1,
            "non_arc_fraction": 0.0,
        },
        {
            "name": "nvarc_rebuilt_v2_balanced",
            "weight": 0.25,
            "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
            "split": "train",
            "arc_source": "nvarc_messages",
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": DEFAULT_SEED + 202,
            "support_pair_mode": "original",
            "support_pack_policy": "anchor_then_left_trunc",
            "max_support_pairs": -1,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
            "support_reorders_per_holdout": 1,
            "non_arc_fraction": 0.0,
        },
    ],
    "non_arc_fraction": 0.0,
    "preserve_record_order": False,
}

QWEN4B_70_20_5_5_SUPPLEMENT_MIX = {
    "sources": [
        {
            "name": "nvarc_rebuilt_v2_balanced",
            "weight": 4.0,
            "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
            "split": "train",
            "arc_source": "nvarc_messages",
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": DEFAULT_SEED + 202,
            "support_pair_mode": "original",
            "support_pack_policy": "anchor_then_left_trunc",
            "max_support_pairs": -1,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
            "support_reorders_per_holdout": 1,
            "non_arc_fraction": 0.0,
        },
        {
            "name": "arc_agi_mega",
            "weight": 1.0,
            "dataset_name": "mindware/arc-agi-mega",
            "split": "train",
            "arc_source": "arc_json",
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": DEFAULT_SEED,
            "apply_augs": False,
            "variants_per_task": 1,
            "train_pairs_as_tests": True,
            "support_pair_mode": "original",
            "support_pack_policy": "anchor_then_left_trunc",
            "max_support_pairs": -1,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
            "support_reorders_per_holdout": 1,
            "prompt_format": "digits_holdout",
            "non_arc_fraction": 0.0,
        },
        {
            "name": "nvarc_arc_gen_v2_addon",
            "weight": 1.0,
            "dataset_name": "mindware/nvarc-arc-gen-v2-addon",
            "split": "train",
            "arc_source": "nvarc_messages",
            "streaming": True,
            "shuffle_buffer_size": 4096,
            "seed": DEFAULT_SEED + 101,
            "support_pair_mode": "original",
            "support_pack_policy": "anchor_then_left_trunc",
            "max_support_pairs": -1,
            "holdouts_per_row": "all",
            "holdout_strategy": "all",
            "support_reorders_per_holdout": 1,
            "non_arc_fraction": 0.0,
        },
    ],
    "non_arc_fraction": 0.0,
    "preserve_record_order": False,
}

PRESETS = {
    "t5gemma_10pct": DEFAULT_T5GEMMA_MIX,
    "qwen4b_70_20_5_5": QWEN4B_70_20_5_5_SUPPLEMENT_MIX,
}


def _with_local_nvarc_sources(cfg: dict[str, Any], data_root: str | None) -> dict[str, Any]:
    if not data_root:
        data_root = os.environ.get("NVARC_DATA_ROOT")
    if not data_root:
        return cfg
    root = Path(data_root).expanduser().resolve()
    replacements = {
        "nvarc_arc_gen_v2_addon": root / "nvarc_arc_gen_v2_addon_hf" / "data" / "train" / "*.parquet",
        "nvarc_rebuilt_v2_balanced": root / "nvarc_augmented_rebuilt_v2_balanced_hf" / "data" / "train" / "*.parquet",
    }
    out = json.loads(json.dumps(cfg))
    for source in out.get("sources", []):
        name = str(source.get("name") or "")
        local_glob = replacements.get(name)
        if not local_glob:
            continue
        if not local_glob.parent.is_dir():
            raise FileNotFoundError(f"Local source directory not found for {name}: {local_glob.parent}")
        source["dataset_name"] = "parquet"
        source["data_files"] = str(local_glob)
        source["streaming"] = True
        source.pop("data_dir", None)
    return out


def _default_added_rows(broken_rows: int, final_mix_fraction: float) -> int:
    if not 0.0 < final_mix_fraction < 1.0:
        raise ValueError("--final-mix-fraction must be between 0 and 1")
    return round((broken_rows * final_mix_fraction) / (1.0 - final_mix_fraction))


def _load_json_arg(value: str | None) -> dict[str, Any]:
    if not value:
        return json.loads(json.dumps(DEFAULT_T5GEMMA_MIX))
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def _preset_config(name: str) -> dict[str, Any]:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; valid presets: {', '.join(sorted(PRESETS))}")
    return json.loads(json.dumps(PRESETS[name]))


def _clean_digit_grid_text(value: Any) -> str | None:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if text.endswith("<|im_end|>"):
        text = text[: -len("<|im_end|>")].strip()
    if not text:
        return None
    rows = [row.strip() for row in text.splitlines() if row.strip()]
    if not rows:
        return None
    width = len(rows[0])
    if width <= 0 or any(len(row) != width for row in rows):
        return None
    if any(ch not in "0123456789" for row in rows for ch in row):
        return None
    return "\n".join(rows)


def _digit_holdout_to_messages(prompt: str, answer: str) -> list[dict[str, str]] | None:
    """Convert compact ``input=output;query=`` records back to NVARC chat turns."""
    parts = [part.strip() for part in str(prompt or "").strip().split(";") if part.strip()]
    if not parts or not any("=" in part for part in parts):
        return None

    messages: list[dict[str, str]] = []
    saw_query = False
    for part in parts:
        if "=" not in part:
            return None
        lhs, rhs = part.split("=", 1)
        user_grid = _clean_digit_grid_text(lhs)
        if user_grid is None:
            return None
        rhs = rhs.strip()
        if rhs:
            assistant_grid = _clean_digit_grid_text(rhs)
        else:
            assistant_grid = _clean_digit_grid_text(answer)
            saw_query = True
        if assistant_grid is None:
            return None
        messages.append({"role": "user", "content": user_grid})
        messages.append({"role": "assistant", "content": assistant_grid})

    return messages if saw_query else None


def _arc_task_to_messages(task: dict[str, Any]) -> list[dict[str, str]] | None:
    messages: list[dict[str, str]] = []
    for example in task.get("train", []) or []:
        if not isinstance(example, dict) or not is_grid(example.get("input")) or not is_grid(example.get("output")):
            continue
        messages.append({"role": "user", "content": grid_to_nvarc_string(example["input"])})
        messages.append({"role": "assistant", "content": grid_to_nvarc_string(example["output"])})
    test_examples = task.get("test", []) or []
    if not isinstance(test_examples, list) or not test_examples:
        return None
    test = test_examples[0]
    if not isinstance(test, dict) or not is_grid(test.get("input")) or not is_grid(test.get("output")):
        return None
    messages.append({"role": "user", "content": grid_to_nvarc_string(test["input"])})
    messages.append({"role": "assistant", "content": grid_to_nvarc_string(test["output"])})
    return messages if messages else None


def _legacy_arc_record_to_messages(prompt: str, answer: str) -> list[dict[str, str]] | None:
    task = prompt_to_arc_task(prompt, answer)
    if not task:
        return None
    return _arc_task_to_messages(task)


def _record_to_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    prompt = str(record.get("prompt") or "").strip()
    answer = str(record.get("correct_answer") or "").strip()
    if not prompt or not answer:
        return None

    messages = _digit_holdout_to_messages(prompt, answer)
    if messages is not None:
        return messages

    messages = _legacy_arc_record_to_messages(prompt, answer)
    if messages is not None:
        return messages

    user_grid = _clean_digit_grid_text(prompt)
    assistant_grid = _clean_digit_grid_text(answer)
    if user_grid is not None and assistant_grid is not None:
        return [
            {"role": "user", "content": user_grid},
            {"role": "assistant", "content": assistant_grid},
        ]

    return None


def _record_to_chat_row(record: dict[str, Any], idx: int) -> dict[str, Any]:
    messages = _record_to_messages(record)
    if messages is None:
        raise ValueError(f"Record {idx} cannot be converted to tokenizer-compatible NVARC chat")

    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    source = str(metadata.get("hf_mixture_source") or metadata.get("source") or "mix")
    group_key = str(record.get("ttt_group_key") or metadata.get("ttt_group_key") or idx)
    safe_group = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in group_key)[:96]
    return {
        "puzzle_name": f"t5mix_{idx:07d}_{source}_{safe_group}",
        "messages": messages,
    }


def _records_to_chat_rows(records: list[dict[str, Any]], *, progress_every: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total = len(records)
    for idx, record in enumerate(records):
        rows.append(_record_to_chat_row(record, idx))
        if progress_every > 0 and (idx + 1) % progress_every == 0:
            print(f"converted_chat_rows={idx + 1}/{total}", flush=True)
    return rows


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    rows = args.rows
    if rows is None:
        rows = _default_added_rows(args.broken_rows, args.final_mix_fraction)
    if rows <= 0:
        raise ValueError("row count must be positive")

    cfg = _load_json_arg(args.sources_json) if args.sources_json else _preset_config(args.preset)
    cfg = _with_local_nvarc_sources(cfg, args.data_root)
    cfg.setdefault("non_arc_fraction", 0.0)
    cfg.setdefault("preserve_record_order", False)

    rng = random.Random(args.seed)
    records, meta = load_hf_pretraining_records(
        cfg,
        record_limit=rows,
        rng=rng,
        verbose=args.verbose,
    )
    chat_rows = _records_to_chat_rows(records, progress_every=args.progress_every)

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "train.parquet"
    Dataset.from_list(chat_rows).to_parquet(str(parquet_path))

    summary = {
        "status": "ok",
        "rows": len(chat_rows),
        "parquet": str(parquet_path),
        "broken_rows": args.broken_rows,
        "final_mix_fraction": args.final_mix_fraction,
        "seed": args.seed,
        "preset": args.preset,
        "source_meta": meta,
    }
    summary_path = out_dir / "manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, help="Output directory for train.parquet and manifest.json")
    parser.add_argument("--rows", type=int, default=None, help="Exact number of added mix rows")
    parser.add_argument("--broken-rows", type=int, default=BROKEN_NVARC_TRAIN_ROWS)
    parser.add_argument("--final-mix-fraction", type=float, default=DEFAULT_FINAL_MIX_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="t5gemma_10pct",
        help=(
            "Source mix preset. qwen4b_70_20_5_5 should be used with "
            "--final-mix-fraction 0.30, producing a supplement that makes "
            "original NVARC 70%% of final rows."
        ),
    )
    parser.add_argument(
        "--sources-json",
        default=None,
        help="Optional JSON string or file overriding the default 70/5/25 T5Gemma mix",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Optional local data repo root; when set, private NVARC mix sources are read from local parquet.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10_000)
    return parser.parse_args()


def main() -> int:
    summary = build_dataset(parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    code = main()
    # Some HF streaming / Arrow stacks can abort during interpreter teardown
    # after all data has been written. Exit directly once the manifest is durable.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
