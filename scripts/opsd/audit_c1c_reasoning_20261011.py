#!/usr/bin/env python3
"""Verify full source reasoning in every frozen C1c row; CPU only, no evaluation labels."""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, output_path, read_json, write_json
from scripts.opsd.dataset import target_text
from scripts.opsd.hinted_dataset import content_through_grid, lengths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "direct", "tokenizer", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--serving-tokenizer", help="Optional token-ID comparison against the pinned deployment tokenizer")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    serving = AutoTokenizer.from_pretrained(a.serving_tokenizer, local_files_only=True) if a.serving_tokenizer else None
    data = Path(a.data)
    receipt = read_json(data / "dataset_receipt.json")
    details, role_stats, tokenizer_mismatches = [], {}, []
    for role in ("train", "validation"):
        path = data / (role + ".jsonl")
        assert file_hash(path) == receipt["sets"][role]["sha256"]
        values = []
        for row in map(json.loads, path.read_text().splitlines()):
            trace_path = Path(a.direct) / "traces" / f'{row["task"]}_{row["test_index"]}_a{row["attempt"]}.json.gz'
            assert file_hash(trace_path) == row["source_sha256"]
            with gzip.open(trace_path, "rt") as source:
                trace = json.load(source)
            content = content_through_grid(trace["content"])
            expected = target_text({"reasoning": trace["reasoning"], "content": content})
            assert tok.decode(row["input_ids"][row["prompt_tokens"]:], skip_special_tokens=False) == expected
            if serving:
                n = row["prompt_tokens"]
                for side, text, ids in (("prompt", tok.decode(row["input_ids"][:n], skip_special_tokens=False), row["input_ids"][:n]),
                                        ("target", expected, row["input_ids"][n:])):
                    served_ids = serving(text, add_special_tokens=False)["input_ids"]
                    if served_ids != ids:
                        tokenizer_mismatches.append({"task": row["task"], "test_index": row["test_index"],
                            "attempt": row["attempt"], "side": side, "training_tokens": len(ids), "serving_tokens": len(served_ids)})
            reason = trace["reasoning"].strip("\n")
            value = {"task": row["task"], "test_index": row["test_index"], "attempt": row["attempt"],
                     "role": role, "candidate_sha256": row["candidate_sha256"],
                     "reasoning_tokens": len(tok(reason, add_special_tokens=False)["input_ids"]),
                     "content_tokens": len(tok(content, add_special_tokens=False)["input_ids"]),
                     "completion_tokens": row["completion_tokens"], "total_tokens": len(row["input_ids"]),
                     "reasoning_start": reason[:400], "reasoning_end": reason[-400:]}
            values.append(value)
            details.append(value)
        role_stats[role] = {"rows": len(values), "reasoning_lengths": lengths([r["reasoning_tokens"] for r in values]),
                            "content_lengths": lengths([r["content_tokens"] for r in values])}
    ordered = sorted(details, key=lambda r: (r["reasoning_tokens"], r["candidate_sha256"]))
    examples = [ordered[i] for i in sorted({0, len(ordered) // 2, len(ordered) - 1})] if ordered else []
    result = {"created_ct": now(), "passed": True, "evaluation_solutions_opened": False, "gpu_allocated": False,
              "rows_checked": len(details), "all_targets_match_full_source_reasoning_and_content": True,
              "dataset_receipt_sha256": file_hash(data / "dataset_receipt.json"), "roles": role_stats,
              "reasoning_lengths": lengths([r["reasoning_tokens"] for r in details]),
              "content_lengths": lengths([r["content_tokens"] for r in details]),
              "serving_tokenizer_checked": a.serving_tokenizer, "tokenizer_mismatches": tokenizer_mismatches,
              "examples": examples, "rows": [{k: v for k, v in r.items() if not k.startswith("reasoning_")
                                               or k == "reasoning_tokens"} for r in details]}
    write_json(output_path(a.out), result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
