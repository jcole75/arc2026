#!/usr/bin/env python3
"""Distillation traffic for router KD (D3 of research/router_kd_pilot_runbook.md): every reply of every session, packed per context run.

Unlike ``scripts/build_sft_dataset.py`` (which keeps only efficient segments of completed levels) nothing is selected: KD needs the teacher's
distribution on the student's own kind of traffic, and the base model's replies are exactly that.  Per session log (raw harness
``*_requests.jsonl`` or compact ``request_logs/<stem>.jsonl``): the calls are grouped into context runs (a trim starts a new run, as in
build_sft_dataset), and one example = the conversation at the end of the run, cut after its last located reply, with ``loss`` true on every
located reply (each loss position sees exactly its own context under causal attention).

    build   python -m scripts.router_kd.data build RUN_DIR [RUN_DIR ...] --out DIR [--holdout g1,g2,...] [--max-tokens 163840]
            -> DIR/examples.jsonl (+ summary.json); split = "held" for the held-out games (build_sft_dataset.HOLDOUT by default)
    index   python -m scripts.router_kd.data index DIR --meta META [--workers 16]
            -> DIR/index.jsonl: per example the exact token count (served template + image expansion) and the number of target tokens
    select  python -m scripts.router_kd.data select DIR --train-targets 1000000 --held-targets 120000 [--seed 0]
            -> DIR/selection.json: the example ids of the pilot (train) and of the held-out KL set (held), by target-token budget

Encoding for the model (:class:`Encoder`): ``scripts.train_flashnext_sft.encode`` (served chat template, served processor, image expansion
checked against the processor) -> input ids, pixel values, grid, mm token types, and the target token positions (labels != -100).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

try:  # ARC-3's session-log tooling (build / held cuts); not needed for pre-tokenized ARC-2 examples (arc2_examples.py)
    from scripts import build_sft_dataset as sft
except ImportError:  # pragma: no cover - ARC-2 staging without ARC-3's scripts
    sft = None

FORMAT = "arc3-router-kd-examples-v1"


def run_examples(run_label: str, stem: str, calls: list[dict[str, Any]], counters: dict[str, int], *, max_tokens: int) -> list[dict[str, Any]]:
    """One example per context run of a session, every located reply flagged for loss."""
    answers, run_of = sft.responses(calls)
    counters["calls"] += len(calls)
    counters["replies_missing"] += sum(1 for a in answers if not a)
    by_run: dict[int, list[int]] = defaultdict(list)
    for i, located in enumerate(answers):
        if located:
            by_run[run_of[i]].append(i)
    out = []
    for run, part in sorted(by_run.items()):
        last = max(part)
        after = sft.continuation(calls, last)
        messages = after["messages"][: max(answers[last]) + 1]
        loss = [False] * len(messages)
        for i in part:
            for j in answers[i]:
                if j < len(loss):
                    loss[j] = True
        tokens = sft._context_tokens(calls, last)
        if tokens > max_tokens:
            counters["dropped_too_long"] += 1
            continue
        out.append({"id": f"{run_label}:{stem}:r{run}", "run": run_label, "session": stem, "game": sft.game_key(stem), "messages": messages,
                    "tools": after.get("tools") or [], "chat_template_kwargs": after.get("chat_template_kwargs") or {}, "loss": loss,
                    "n_loss_messages": sum(loss), "prompt_tokens_recorded": tokens,
                    "n_images": sum(1 for m in messages if isinstance(m.get("content"), list) for p in m["content"]
                                    if isinstance(p, dict) and p.get("type") == "image_url")})
        counters["replies"] += sum(loss)
    return out


def build(runs: list[Path], out_dir: Path, *, holdout: set[str], max_tokens: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = defaultdict(int)
    per_game: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    tmp = out_dir / "examples.jsonl.part"
    with open(tmp, "w", encoding="utf-8") as fh:
        for run_dir in runs:
            for stem, path in sorted(sft.session_logs(run_dir).items()):
                calls = sft.load_calls(path)
                for ex in run_examples(run_dir.name, stem, calls, counters, max_tokens=max_tokens):
                    ex["split"] = "held" if ex["game"] in holdout else "train"
                    fh.write(json.dumps(ex, ensure_ascii=True) + "\n")
                    counters["examples"] += 1
                    per_game[ex["game"]]["examples"] += 1
                    per_game[ex["game"]]["replies"] += ex["n_loss_messages"]
                    per_game[ex["game"]]["context_tokens"] += ex["prompt_tokens_recorded"]
    tmp.replace(out_dir / "examples.jsonl")
    summary = {"format": FORMAT, "runs": [str(r) for r in runs], "holdout": sorted(holdout), "max_tokens": max_tokens,
               "counters": dict(counters), "per_game": {g: dict(v) for g, v in sorted(per_game.items())}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


EXAMPLE_FILES = ("examples.jsonl", "examples_held_cut.jsonl")


def iter_examples(directory: Path, ids: set[str] | None = None) -> Iterator[dict[str, Any]]:
    for fname in EXAMPLE_FILES:
        path = Path(directory) / fname
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if ids is None:
                    yield json.loads(line)
                    continue
                head = line[:400]
                key = head.split('"id": "', 1)[1].split('"', 1)[0] if '"id": "' in head else None
                if key is None or key in ids:
                    ex = json.loads(line)
                    if ex["id"] in ids:
                        yield ex


def cut_example(example: dict[str, Any], j: int) -> dict[str, Any]:
    """The context run up to and including message ``j`` (a reply): exactly the conversation of that earlier call plus its reply."""
    messages, loss = example["messages"][: j + 1], example["loss"][: j + 1]
    return dict(example, id=f"{example['id']}#m{j}", base_id=example["id"], messages=messages, loss=loss, n_loss_messages=sum(loss),
                n_images=sum(1 for m in messages if isinstance(m.get("content"), list) for p in m["content"]
                             if isinstance(p, dict) and p.get("type") == "image_url"), prompt_tokens_recorded=None)


def held_cuts(directory: Path, meta: Path, *, tokens: int, min_len: int, max_len: int, seed: int) -> dict[str, Any]:
    """Held-out set of many short contexts instead of a few ~114k-token runs: each held run (shuffled) is cut at its last reply that fits a
    length drawn uniformly from [min_len, max_len] (exact served token counts), until ``tokens`` context tokens; written to
    ``examples_held_cut.jsonl``.  More games and replies per evaluated token, so the KL spread is meaningful."""
    enc = Encoder(meta)
    rng = random.Random(seed + 1)
    held = sorted((ex for ex in iter_examples(directory) if ex.get("split") == "held" and "#m" not in ex["id"]), key=lambda e: e["id"])
    rng.shuffle(held)
    picked, total, targets = [], 0, 0
    out_path = Path(directory) / "examples_held_cut.jsonl"
    tmp = out_path.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        for ex in held:
            if total >= tokens:
                break
            target_len = rng.randint(min_len, max_len)
            idx = [i for i, f in enumerate(ex["loss"]) if f]
            lo, hi, best = 0, len(idx) - 1, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = enc.count(cut_example(ex, idx[mid]))
                if c["n_tokens"] <= target_len:
                    best, lo = (idx[mid], c), mid + 1
                else:
                    hi = mid - 1
            if best is None:
                continue
            cut = cut_example(ex, best[0])
            fh.write(json.dumps(cut, ensure_ascii=True) + "\n")
            picked.append(cut["id"])
            total += best[1]["n_tokens"]
            targets += best[1]["n_targets"]
    tmp.replace(out_path)
    games = sorted({p.split(":")[1].split("-")[0] for p in picked if ":" in p})
    return {"ids": picked, "targets": targets, "tokens": total, "games": games, "mode": "cut", "min_len": min_len, "max_len": max_len}


# ------------------------------------------------------------------------------------------------------------------------ encoding
class Encoder:
    """Served-template encoding (``scripts.train_flashnext_sft.encode``) -> the dict the KD scripts consume."""

    def __init__(self, meta: Path | str):
        self.meta = meta
        self.renderer = None

    def _load(self):
        if self.renderer is not None:
            return
        meta = self.meta
        from transformers import AutoProcessor, AutoTokenizer  # noqa: PLC0415

        from scripts.check_sft_formatting import Renderer  # noqa: PLC0415

        self.renderer = Renderer(Path(meta))
        self.tokenizer = AutoTokenizer.from_pretrained(str(meta))
        self.processor = AutoProcessor.from_pretrained(str(meta))

    def __call__(self, example: dict[str, Any]) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        if "input_ids" in example:  # pre-tokenized (arc2_examples.py): targets are the reply tokens from target_start on
            ids = torch.tensor(example["input_ids"], dtype=torch.long)
            targets = torch.arange(max(1, int(example["target_start"])), ids.numel())
            return {"id": example["id"], "game": example.get("game"), "split": example.get("split"), "input_ids": ids, "targets": targets,
                    "ids_sha256": hashlib.sha256(ids.numpy().astype("int64").tobytes()).hexdigest()}
        self._load()
        from scripts.train_flashnext_sft import encode  # noqa: PLC0415

        enc = encode(example, self.renderer, self.tokenizer, self.processor)
        ids = enc["input_ids"][0]
        labels = enc["labels"][0]
        targets = torch.nonzero(labels != -100).flatten()
        targets = targets[targets > 0]          # position 0 has no predicting hidden state
        out = {"id": example["id"], "game": example.get("game"), "split": example.get("split"), "input_ids": ids, "targets": targets,
               "ids_sha256": hashlib.sha256(ids.numpy().astype("int64").tobytes()).hexdigest()}
        for key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
            if key in enc:
                out[key] = enc[key]
        return out

    def count(self, example: dict[str, Any]) -> dict[str, Any]:
        """Exact token count and target-token count without running the image processor."""
        if "input_ids" in example:
            return {"id": example["id"], "game": example.get("game"), "split": example.get("split"), "n_tokens": len(example["input_ids"]),
                    "n_targets": len(example["input_ids"]) - int(example["target_start"])}
        self._load()
        from scripts.train_flashnext_sft import target_char_spans  # noqa: PLC0415

        from scripts.check_sft_formatting import image_tokens  # noqa: PLC0415

        text, spans = target_char_spans(self.renderer, example)
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        n_targets = sum(1 for a, b in enc["offset_mapping"] if any(s <= a and b <= e for s, e in spans))
        n_tokens = len(enc["input_ids"]) + sum(image_tokens(p["image_url"]["url"]) - 1 for m in example["messages"]
                                               if isinstance(m.get("content"), list) for p in m["content"]
                                               if isinstance(p, dict) and p.get("type") == "image_url")
        return {"id": example["id"], "game": example.get("game"), "split": example.get("split"), "n_tokens": n_tokens, "n_targets": n_targets,
                "n_loss_messages": example.get("n_loss_messages")}


_WORKER: Encoder | None = None


def _count_worker(args):
    global _WORKER
    meta, line = args
    if _WORKER is None:
        _WORKER = Encoder(meta)
    ex = json.loads(line)
    try:
        return _WORKER.count(ex)
    except Exception as exc:  # noqa: BLE001 - recorded, the example is skipped by select
        return {"id": ex["id"], "game": ex.get("game"), "split": ex.get("split"), "error": f"{type(exc).__name__}: {exc}"[:300]}


def index(directory: Path, meta: Path, *, workers: int = 8) -> dict[str, Any]:
    lines = (Path(directory) / "examples.jsonl").read_text(encoding="utf-8").splitlines()
    rows = []
    if workers <= 1:
        rows = [_count_worker((str(meta), ln)) for ln in lines]
    else:
        with cf.ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_count_worker, [(str(meta), ln) for ln in lines], chunksize=4))
    with open(Path(directory) / "index.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ok = [r for r in rows if "error" not in r]
    return {"examples": len(rows), "errors": len(rows) - len(ok), "tokens": sum(r["n_tokens"] for r in ok),
            "targets": {s: sum(r["n_targets"] for r in ok if r["split"] == s) for s in ("train", "held")}}


def select(directory: Path, *, train_targets: int, held_targets: int, seed: int = 0, max_tokens: int | None = None,
           held_mode: str = "whole", meta: Path | None = None, held_tokens: int = 500_000, held_min_len: int = 8192,
           held_max_len: int = 60000) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in (Path(directory) / "index.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "error" not in r and r["n_targets"] > 0 and (max_tokens is None or r["n_tokens"] <= max_tokens)]
    rng = random.Random(seed)
    out: dict[str, Any] = {"seed": seed, "max_tokens": max_tokens}
    splits = [("train", train_targets)] + ([("held", held_targets)] if held_mode == "whole" else [])
    if held_mode == "cut":
        out["held"] = held_cuts(directory, meta, tokens=held_tokens, min_len=held_min_len, max_len=held_max_len, seed=seed)
    for split, budget in splits:
        pool = sorted((r for r in rows if r["split"] == split), key=lambda r: r["id"])
        rng.shuffle(pool)
        picked, n = [], 0
        for r in pool:
            if n >= budget:
                break
            picked.append(r["id"])
            n += r["n_targets"]
        out[split] = {"ids": picked, "targets": n, "tokens": sum(r["n_tokens"] for r in pool if r["id"] in set(picked)),
                      "games": sorted({r["game"] for r in pool if r["id"] in set(picked)})}
    (Path(directory) / "selection.json").write_text(json.dumps(out, indent=1) + "\n")
    return {k: ({kk: vv for kk, vv in v.items() if kk != "ids"} | {"examples": len(v["ids"])} if isinstance(v, dict) else v) for k, v in out.items()}


def selection_ids(directory: Path, split: str) -> list[str]:
    return json.loads((Path(directory) / "selection.json").read_text())[split]["ids"]


# ------------------------------------------------------------------------------------------------------------- synthetic (tests)
def synthetic_sequences(n: int, length: int, *, vocab: int = 400, seed: int = 0, reply_every: int = 0, reply_len: int = 0,
                        split: str = "train") -> list[dict[str, Any]]:
    """Token-id sequences with reply spans, the same dict layout as :class:`Encoder` (no images)."""
    import torch  # noqa: PLC0415

    g = torch.Generator().manual_seed(seed)
    out = []
    for k in range(n):
        ids = torch.randint(2, vocab, (length,), generator=g)
        if reply_every:
            targets = torch.cat([torch.arange(s, min(length, s + reply_len)) for s in range(reply_every, length, reply_every)])
        else:
            targets = torch.arange(1, length)
        out.append({"id": f"syn-{split}-{seed}-{k}", "game": f"g{k % 3}", "split": split, "input_ids": ids, "targets": targets,
                    "ids_sha256": hashlib.sha256(ids.numpy().astype("int64").tobytes()).hexdigest()})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("runs", nargs="+", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--holdout", default=",".join(sft.HOLDOUT))
    b.add_argument("--max-tokens", type=int, default=163840)
    ix = sub.add_parser("index")
    ix.add_argument("dir", type=Path)
    ix.add_argument("--meta", type=Path, required=True)
    ix.add_argument("--workers", type=int, default=8)
    se = sub.add_parser("select")
    se.add_argument("dir", type=Path)
    se.add_argument("--train-targets", type=int, default=1_000_000)
    se.add_argument("--held-targets", type=int, default=120_000)
    se.add_argument("--max-tokens", type=int, default=None)
    se.add_argument("--seed", type=int, default=0)
    se.add_argument("--held-mode", choices=("whole", "cut"), default="cut")
    se.add_argument("--meta", type=Path, default=None, help="served tokenizer/template dir (needed for --held-mode cut)")
    se.add_argument("--held-tokens", type=int, default=500_000)
    se.add_argument("--held-min-len", type=int, default=8192)
    se.add_argument("--held-max-len", type=int, default=60000)
    a = p.parse_args(argv)
    if a.cmd == "build":
        res = build(a.runs, a.out, holdout={g for g in a.holdout.split(",") if g}, max_tokens=a.max_tokens)
        print(json.dumps(res["counters"]))
    elif a.cmd == "index":
        print(json.dumps(index(a.dir, a.meta, workers=a.workers)))
    else:
        print(json.dumps(select(a.dir, train_targets=a.train_targets, held_targets=a.held_targets, seed=a.seed, max_tokens=a.max_tokens,
                                held_mode=a.held_mode, meta=a.meta, held_tokens=a.held_tokens, held_min_len=a.held_min_len,
                                held_max_len=a.held_max_len)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
