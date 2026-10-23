#!/usr/bin/env python3
"""ARC-2 router-KD examples from direct_arm.py ``--save-traces`` output (fnx_reap / fnx_acc runs), 2026-10-22 (moeprune, step 2).

ARC-3's ``data.py build`` reads game-session logs; ARC-2 traffic is one request per test output, text only, so each trace becomes one
pre-tokenized example: the served chat template renders the request (``messages`` + generation prompt, reasoning effort as served), and
the model's own reply is appended as generated -- ``reasoning`` + ``\\n</think>\\n\\n`` + ``content`` + ``<|im_end|>`` (a ``length`` finish
keeps the truncated reasoning only).  Every reply token is a KD target.  ``data.Encoder`` passes such examples through unchanged.

Split by task (all outputs of a task on one side): ``--held-frac`` of the tasks are "held" (mask-ladder / held-out KL), the rest "train".
Writes DIR/examples.jsonl, DIR/index.jsonl and DIR/selection.json (train / held ids by target-token budget, as ``data.select``).

    python -m scripts.router_kd.arc2_examples TRACES_DIR [TRACES_DIR ...] --meta META --out DIR [--effort xhigh] [--held-frac 0.15]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path


def renderer(meta: Path):
    import jinja2  # noqa: PLC0415

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def _raise(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise
    return env.from_string((meta / "chat_template.jinja").read_text())


def reply_text(tr: dict) -> str:
    reasoning, content = tr.get("reasoning") or "", tr.get("content") or ""
    if tr.get("finish") == "length" and not content:
        return reasoning
    return f"{reasoning}\n</think>\n\n{content}<|im_end|>"


def build(trace_dirs: list[Path], meta: Path, out: Path, *, effort: str, held_frac: float, seed: int, max_tokens: int,
          train_targets: int, held_targets: int) -> dict:
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(meta / "tokenizer.json"))
    tm = renderer(meta)
    files = sorted(f for d in trace_dirs for f in Path(d).glob("*.json.gz"))
    tasks = sorted({json.load(gzip.open(f, "rt"))["task"] for f in files})
    rng = random.Random(seed)
    held_tasks = set(rng.sample(tasks, max(1, round(held_frac * len(tasks))))) if tasks else set()
    out.mkdir(parents=True, exist_ok=True)
    rows, counters = [], {"trace_files": len(files), "dropped_too_long": 0, "dropped_empty": 0}
    with open(out / "examples.jsonl", "w", encoding="utf-8") as fh:
        for f in files:
            tr = json.load(gzip.open(f, "rt"))
            reply = reply_text(tr)
            if not reply.strip():
                counters["dropped_empty"] += 1
                continue
            prompt = tm.render(messages=tr["messages"], add_generation_prompt=True, reasoning_effort=effort)
            p_ids = tok.encode(prompt, add_special_tokens=False).ids
            r_ids = tok.encode(reply, add_special_tokens=False).ids
            ids = p_ids + r_ids
            if len(ids) > max_tokens:
                counters["dropped_too_long"] += 1
                continue
            ex = {"id": f"{f.parent.parent.name}:{f.name[:-len('.json.gz')]}", "game": tr["task"],
                  "split": "held" if tr["task"] in held_tasks else "train", "finish": tr.get("finish"),
                  "input_ids": ids, "target_start": len(p_ids), "n_tokens": len(ids), "n_targets": len(r_ids)}
            fh.write(json.dumps(ex) + "\n")
            rows.append({k: ex[k] for k in ("id", "game", "split", "n_tokens", "n_targets")})
    with open(out / "index.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    sel = {"seed": seed, "max_tokens": max_tokens, "held_tasks": sorted(held_tasks)}
    for split, budget in (("train", train_targets), ("held", held_targets)):
        pool = sorted((r for r in rows if r["split"] == split), key=lambda r: r["id"])
        rng.shuffle(pool)
        picked, n, t = [], 0, 0
        for r in pool:
            if n >= budget:
                break
            picked.append(r["id"]); n += r["n_targets"]; t += r["n_tokens"]
        sel[split] = {"ids": picked, "targets": n, "tokens": t, "games": sorted({r["game"] for r in pool if r["id"] in set(picked)})}
    (out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    summary = {"format": "arc2-router-kd-examples-v1", "traces": [str(d) for d in trace_dirs], "effort": effort, **counters,
               "examples": len(rows), "tasks": len(tasks), "held_tasks": len(held_tasks),
               "targets": {s: sum(r["n_targets"] for r in rows if r["split"] == s) for s in ("train", "held")},
               "selected": {s: {k: v for k, v in sel[s].items() if k not in ("ids", "games")} | {"examples": len(sel[s]["ids"])}
                            for s in ("train", "held")},
               "template_sha256": hashlib.sha256((meta / "chat_template.jinja").read_bytes()).hexdigest()[:12]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--meta", type=Path, required=True, help="served tokenizer.json + chat_template.jinja")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--effort", default="xhigh")
    p.add_argument("--held-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--train-targets", type=int, default=10**9)
    p.add_argument("--held-targets", type=int, default=10**9)
    a = p.parse_args(argv)
    print(json.dumps(build(a.traces, a.meta, a.out, effort=a.effort, held_frac=a.held_frac, seed=a.seed, max_tokens=a.max_tokens,
                           train_targets=a.train_targets, held_targets=a.held_targets), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
