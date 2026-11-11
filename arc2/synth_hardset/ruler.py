"""
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: The plan's one ruler, written once (plan section 4). Scores the NVARC 4B grid model, optionally
  with a LoRA adapter, on all 120 public-eval tasks and reports three splits: the 18 hard-set
  puzzles, the other 102, and Jack's 4 atlas extras (which sit inside the 102; reported separately,
  never trained on). Scoring is the official two-attempt union rule: a test case is solved when either
  attempt equals the answer; a task scores solved cases / test cases; a split's number is the sum of
  task scores (so "2.5 of 18" reads directly) plus that over the split size.
  Attempt protocol (fixed; do not tune per run): the task is shown in two views, as given and
  transposed (view 4 of common.d4_views), colours untouched; each is decoded greedily (temperature 0)
  with vLLM and mapped back; attempt 1 is the as-given answer, attempt 2 the transposed one (when it
  differs). Changed from eight views on 19-Oct-2026 before any number was recorded: on the GB10 Spark
  eight views took about two hours per scoring pass, which would have held the loop to a handful of
  arms a day. No test-time training: this
  ruler measures what fine-tuning on a family puts into the weights, not NVARC's full pipeline.
  Also scores an in-family held-out slice (sft/val.jsonl of a generated set) when --synth-val is
  given, so a run that learned nothing at all is distinguishable from one that learned the family
  but did not transfer.
  Runs on a CUDA box with vLLM (DGX Spark gx10-a424, ~/venv). Output: one JSON per run.
SRP/DRY check: Pass - prompt text uses arc2/training/augment.format_puzzle_qwen (the same text the
  trainer sees); arc2/local_eval.py scores solve() candidate modules on the Kaggle protocol and is
  not built for an adapter sweep with split reporting, so this file does not duplicate it.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from arc2.training.augment import format_puzzle_qwen

from .common import d4_views, load_all_eval
from .families import HARD_SET, JACK_ATLAS_EXTRA


def _inverse_view(a: np.ndarray, vi: int) -> np.ndarray:
    """Undo common.d4_views view vi (rot90 k of a, or of a transposed for vi >= 4)."""
    b = np.rot90(a, -(vi % 4))
    return b.T if vi >= 4 else b


def _parse(text: str):
    rows = [[int(ch) for ch in line if ch.isdigit()] for line in text.strip().split("\n")]
    rows = [r for r in rows if r]
    if not rows or len(rows) > 30 or len({len(r) for r in rows}) != 1 or len(rows[0]) > 30:
        return None
    return np.asarray(rows, dtype=np.int64)


VIEWS = (0, 4)  # as given, transposed


def build_prompts(tasks: dict[str, dict]):
    """One prompt per (task, test index, view)."""
    jobs = []
    for tid, task in tasks.items():
        for ti, test in enumerate(task["test"]):
            for vi in VIEWS:
                view = {
                    "train": [{"input": d4_views(np.asarray(p["input"]))[vi].tolist(),
                               "output": d4_views(np.asarray(p["output"]))[vi].tolist()} for p in task["train"]],
                    "test": [{"input": d4_views(np.asarray(test["input"]))[vi].tolist()}],
                }
                jobs.append((tid, ti, vi, format_puzzle_qwen(view, include_output=False)))
    return jobs


def two_attempts(answers: list[tuple[int, np.ndarray | None]]) -> list[np.ndarray]:
    votes, first, grids = Counter(), {}, {}
    for vi, g in answers:
        if g is None:
            continue
        key = (g.shape, g.tobytes())
        votes[key] += 1
        first.setdefault(key, vi)
        grids[key] = g
    ranked = sorted(votes, key=lambda k: (-votes[k], first[k]))
    return [grids[k] for k in ranked[:2]]


def score(tasks, outputs) -> dict[str, float]:
    """Task score = solved test cases / test cases, either attempt counting."""
    per_task = {}
    for tid, task in tasks.items():
        solved = 0
        for ti, test in enumerate(task["test"]):
            truth = np.asarray(test["output"])
            att = two_attempts(outputs.get((tid, ti), []))
            solved += any(a.shape == truth.shape and np.array_equal(a, truth) for a in att)
        per_task[tid] = solved / len(task["test"])
    return per_task


def make_llm(model: str, adapter: str | None, gpu_util: float, max_len: int):
    from vllm import LLM
    return LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_util, max_model_len=max_len,
               enable_lora=adapter is not None, max_lora_rank=256 if adapter else 16,
               enable_prefix_caching=True, seed=0)


def run(llm, adapter: str | None, tasks: dict[str, dict], max_len: int) -> dict:
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    tok = llm.get_tokenizer()
    jobs = build_prompts(tasks)
    # prompts that cannot fit with room for a 30x30 answer are recorded as no answer
    budget = 30 * 31 + 8
    keep = [j for j in jobs if len(tok.encode(j[3], add_special_tokens=False)) + budget <= max_len]
    sp = SamplingParams(temperature=0.0, max_tokens=budget, stop=["<|im_end|>"])
    lora = LoRARequest("synth", 1, adapter) if adapter else None
    t0 = time.time()
    res = llm.generate([j[3] for j in keep], sp, lora_request=lora)
    outputs: dict = {}
    for (tid, ti, vi, _), r in zip(keep, res):
        g = _parse(r.outputs[0].text)
        outputs.setdefault((tid, ti), []).append((vi, None if g is None else _inverse_view(g, vi)))
    return {"outputs": outputs, "skipped_prompts": len(jobs) - len(keep), "prompts": len(jobs),
            "gen_seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synth-val", default=None, help="sft/val.jsonl of a generated set (in-family check)")
    ap.add_argument("--synth-val-max", type=int, default=150)
    ap.add_argument("--gpu-util", type=float, default=0.35)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--only", default=None, help="comma list of eval ids; smoke tests only, not a ruler reading")
    args = ap.parse_args(argv)

    tasks = load_all_eval()
    if args.only:
        tasks = {t: tasks[t] for t in args.only.split(",")}
    llm = make_llm(args.model, args.adapter, args.gpu_util, args.max_len)
    r = run(llm, args.adapter, tasks, args.max_len)
    per_task = score(tasks, r["outputs"])
    hard = [t for t in HARD_SET if t in per_task]
    other = [t for t in per_task if t not in HARD_SET]
    report = {
        "label": args.label, "model": args.model, "adapter": args.adapter,
        "protocol": "views as-given and transposed, greedy; attempt 1 = as-given, attempt 2 = transposed; two-attempt union; no TTT",
        "hard18": round(sum(per_task[t] for t in hard), 3), "hard18_n": len(hard),
        "other102": round(sum(per_task[t] for t in other), 3), "other102_n": len(other),
        "jack_atlas4": round(sum(per_task.get(t, 0.0) for t in JACK_ATLAS_EXTRA), 3),
        "eval120": round(sum(per_task.values()), 3),
        "hard18_solved": {t: per_task[t] for t in hard if per_task[t] > 0},
        "test_cases": sum(len(t["test"]) for t in tasks.values()),
        "two_distinct_attempts": sum(1 for v in r["outputs"].values() if len(two_attempts(v)) == 2),
        "skipped_prompts": r["skipped_prompts"], "prompts": r["prompts"], "gen_seconds": r["gen_seconds"],
        "per_task": per_task,
    }
    if args.synth_val:
        rows = [json.loads(l) for l in open(args.synth_val)][: args.synth_val_max]
        vt = {row["key"]: {"train": row["train"], "test": row["test"]} for row in rows}
        rv = run(llm, args.adapter, vt, args.max_len)
        pv = score(vt, rv["outputs"])
        fam = Counter()
        tot = Counter()
        for k, s in pv.items():
            f = k.split("-s")[0]
            fam[f] += s
            tot[f] += 1
        report["synth_val"] = {f: f"{fam[f]:.0f}/{tot[f]}" for f in sorted(tot)}
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("label", "hard18", "other102", "jack_atlas4", "eval120", "hard18_solved", "two_distinct_attempts", "test_cases")}
                     | ({"synth_val": report["synth_val"]} if "synth_val" in report else {})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
