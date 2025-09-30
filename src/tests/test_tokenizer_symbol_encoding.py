"""
Tokenizer symbol-encoding test

Usage:
  python -m src.tests.test_tokenizer_symbol_encoding --mode both --num-items 6

- Loads the tokenizer for the configured model (config.MODEL_PATHS[0]).
- Builds a small TTT dataset with make_datasets.
- Runs with encoding off and/or on, to compare tokenization of
  'prompt' and 'correct_answer' strings.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from src.modules.config import DATA_PATH, MODEL_PATHS
from src.modules.config import SYMBOL_ENCODING as CFG_SYMBOL_ENCODING
from src.modules.data_loader import load_data
from src.modules.dataset_generator import make_datasets
import src.modules.grid_utils as gu


def load_tokenizer(model_path: str):
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path)
        return tok, "hf"
    except Exception as e:
        print(f"⚠️  Could not load HuggingFace tokenizer at '{model_path}': {e}")
        print("   Falling back to a simple whitespace tokenizer for demonstration.")

        class DummyTok:
            def encode(self, text: str, add_special_tokens: bool = False):
                # Return per-character code points (clipped) to simulate token ids
                return [ord(c) % 200 for c in text]

            def convert_ids_to_tokens(self, ids):
                # Convert ids back to placeholder tokens (not reversible)
                # This is only for display; shows token ids as strings
                return [f"<id:{i}>" for i in ids]

        return DummyTok(), "dummy"


def set_symbol_encoding(enabled: bool, scheme: str = "letters"):
    # Update in-place to ensure grid_utils sees the change without re-import
    CFG_SYMBOL_ENCODING["enabled"] = bool(enabled)
    CFG_SYMBOL_ENCODING["scheme"] = scheme
    gu.SYMBOL_ENCODING["enabled"] = bool(enabled)
    gu.SYMBOL_ENCODING["scheme"] = scheme


def summarize_sample(tokenizer, items: list[dict[str, Any]], label: str, max_show: int = 3):
    print(f"\n=== {label} (showing up to {max_show}) ===")
    sums = {"prompt": 0, "target": 0}
    if not items:
        print("No items to display.")
        return sums
    show_n = min(max_show, len(items))
    has_convert = hasattr(tokenizer, "convert_ids_to_tokens")
    for i in range(show_n):
        it = items[i]
        prompt = it["prompt"] if isinstance(it, dict) else it[0]
        target = it["target"] if isinstance(it, dict) else it[1]
        pids = tokenizer.encode(prompt, add_special_tokens=False)
        tids = tokenizer.encode(target, add_special_tokens=False)
        sums["prompt"] += len(pids)
        sums["target"] += len(tids)
        print(f"Item {i + 1}:")
        print(f"  prompt[:120]: {prompt[:120]!r}")
        print(f"  target[:120]: {target[:120]!r}")
        # Show token ids
        print(f"  prompt ids (len={len(pids)}): {pids[:40]}")
        print(f"  target ids (len={len(tids)}): {tids[:40]}")
        # Show token strings (character chunks)
        if has_convert:
            ptoks = tokenizer.convert_ids_to_tokens(pids[:40])
            ttoks = tokenizer.convert_ids_to_tokens(tids[:40])
            print(f"  prompt tokens: {ptoks}")
            print(f"  target tokens: {ttoks}")
        else:
            # Fallback: show first 120 characters as a naive char-chunk view
            print(f"  prompt chars: {list(prompt[:120])}")
            print(f"  target chars: {list(target[:120])}")
    return sums


def main():
    ap = argparse.ArgumentParser(description="Tokenizer test for symbol encoding")
    ap.add_argument("--mode", choices=["on", "off", "both"], default="both", help="Encoding mode to test")
    ap.add_argument("--num-items", type=int, default=6, help="Target number of TTT items to generate")
    ap.add_argument("--model-path", type=str, default=None, help="Override model path for tokenizer loading")
    args = ap.parse_args()

    model_path = args.model_path or (MODEL_PATHS[0] if MODEL_PATHS else "")
    tokenizer, kind = load_tokenizer(model_path)
    print(f"Loaded tokenizer type: {kind} from: {model_path}")

    # Load a small dataset
    tasks = load_data(DATA_PATH, limit=3)
    if not tasks:
        print("No tasks loaded; aborting.")
        sys.exit(1)
    keys = list(tasks.keys())

    def build_ttt_snapshot() -> list[dict[str, Any]]:
        ttt_items, _, _ = make_datasets(
            tasks,
            keys,
            target_ttt=max(1, args.num_items),
            target_inference=0,
            airv_enabled_for_model=False,
            enable_token_filtering=False,
        )
        return ttt_items

    totals = {}
    if args.mode in ("off", "both"):
        set_symbol_encoding(False)
        print("\n--- SYMBOL ENCODING: OFF ---")
        ttt_off = build_ttt_snapshot()
        sums_off = summarize_sample(tokenizer, ttt_off, label="Encoding OFF")
        totals["off"] = sums_off

    if args.mode in ("on", "both"):
        set_symbol_encoding(True, "letters")
        print("\n--- SYMBOL ENCODING: ON (letters) ---")
        ttt_on = build_ttt_snapshot()
        sums_on = summarize_sample(tokenizer, ttt_on, label="Encoding ON")
        totals["on"] = sums_on

    # Summary counts
    if "off" in totals and "on" in totals:
        off_p, off_t = totals["off"]["prompt"], totals["off"]["target"]
        on_p, on_t = totals["on"]["prompt"], totals["on"]["target"]
        print("\n=== Token Count Summary ===")
        print(f"OFF  -> prompts: {off_p}, targets: {off_t}, combined: {off_p + off_t}")
        print(f"ON   -> prompts: {on_p}, targets: {on_t}, combined: {on_p + on_t}")
        print(
            "Delta(ON-OFF) -> prompts: "
            f"{on_p - off_p}, targets: {on_t - off_t}, combined: {(on_p + on_t) - (off_p + off_t)}"
        )
    elif "off" in totals:
        off_p, off_t = totals["off"]["prompt"], totals["off"]["target"]
        print("\n=== Token Count Summary (OFF only) ===")
        print(f"OFF  -> prompts: {off_p}, targets: {off_t}, combined: {off_p + off_t}")
    elif "on" in totals:
        on_p, on_t = totals["on"]["prompt"], totals["on"]["target"]
        print("\n=== Token Count Summary (ON only) ===")
        print(f"ON   -> prompts: {on_p}, targets: {on_t}, combined: {on_p + on_t}")

    print("\nDone.")


if __name__ == "__main__":
    main()
