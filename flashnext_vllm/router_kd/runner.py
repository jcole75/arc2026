"""Shared pieces of the router-KD scripts: sequence sources, teacher records, no-grad scoring, held-out KL, window planning.

A *sequence* is the dict of :class:`scripts.router_kd.data.Encoder` (``input_ids`` [T], ``targets`` = token positions whose probability is
modelled, optional ``pixel_values`` / ``image_grid_thw`` / ``mm_token_type_ids``).  The hidden state at position ``p = target - 1`` predicts the
target token; ``positions`` below always mean those hidden-state positions.
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import random
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import torch

from scripts.router_kd import kd
from scripts.router_kd import long_context as lc

TEACHER_FORMAT = "arc3-router-kd-teacher-v1"


# --------------------------------------------------------------------------------------------------------------- sequence sources
def iter_sequences(examples_dir: Path | None, ids: list[str] | None, *, meta: Path | None = None, synthetic: list[dict] | None = None,
                   prefetch: int = 2) -> Iterator[dict[str, Any]]:
    """Encoded sequences in ``ids`` order (examples dir + served encoder), or the given synthetic list; encoding runs in a thread."""
    if synthetic is not None:
        yield from synthetic
        return
    from scripts.router_kd import data  # noqa: PLC0415

    enc = data.Encoder(meta)
    order = {k: i for i, k in enumerate(ids)}
    exs = sorted(data.iter_examples(examples_dir, set(ids)), key=lambda e: order[e["id"]])
    q: queue.Queue = queue.Queue(maxsize=max(1, prefetch))

    def work():
        for ex in exs:
            try:
                q.put(enc(ex))
            except Exception as exc:  # noqa: BLE001 - an unencodable example is reported and skipped
                q.put({"id": ex["id"], "error": f"{type(exc).__name__}: {exc}"[:300]})
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


def model_inputs(model, seq: dict[str, Any]) -> dict[str, Any]:
    return lc.prepare_inputs(model, seq["input_ids"], pixel_values=seq.get("pixel_values"), image_grid_thw=seq.get("image_grid_thw"),
                             mm_token_type_ids=seq.get("mm_token_type_ids"))


def positions_of(seq: dict[str, Any]) -> torch.Tensor:
    t = torch.as_tensor(seq["targets"]).long()
    t = torch.unique(t[t > 0])
    return t - 1


@torch.no_grad()
def hidden_at(model, inputs: dict[str, Any], positions: torch.Tensor, *, chunk: int = lc.CHUNK) -> torch.Tensor:
    """No-grad last hidden states at ``positions`` (sorted) via chunked prefill (stops after the last needed position)."""
    if not len(positions):
        return torch.zeros(0)
    end = int(positions[-1]) + 1
    rows: list[torch.Tensor] = []
    pos_dev = positions

    def take(a: int, b: int, h: torch.Tensor):
        sel = pos_dev[(pos_dev >= a) & (pos_dev < b)]
        if len(sel):
            rows.append(h.index_select(0, (sel - a).to(h.device)))

    lc.prefill(model, inputs, lc.new_cache(model), 0, end, chunk=chunk, on_chunk=take)
    return torch.cat(rows, dim=0)


# ------------------------------------------------------------------------------------------------------------------ teacher records
def record_name(seq_id: str) -> str:
    return hashlib.sha1(seq_id.encode()).hexdigest()[:20] + ".pt"


def teacher_record(model, seq: dict[str, Any], *, k: int = kd.TOPK, chunk: int = lc.CHUNK) -> dict[str, Any]:
    inputs = model_inputs(model, seq)
    pos = positions_of(seq)
    h = hidden_at(model, inputs, pos, chunk=chunk)
    tokens = torch.as_tensor(seq["input_ids"]).long()[pos + 1]
    top = kd.teacher_topk(h, lc.lm_head(model), k=k, tokens=tokens)
    return {"format": TEACHER_FORMAT, "id": seq["id"], "ids_sha256": seq.get("ids_sha256"), "game": seq.get("game"), "split": seq.get("split"),
            "positions": pos.to(torch.int32), "ids": top["ids"], "lp": top["lp"], "nll": top["nll"], "top1": top["top1"]}


def save_record(directory: Path, rec: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / record_name(rec["id"])
    tmp = path.with_suffix(".part")
    torch.save(rec, tmp)
    tmp.replace(path)
    with open(directory / "index.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": rec["id"], "file": path.name, "n": int(len(rec["positions"])), "split": rec.get("split"),
                             "game": rec.get("game"), "nll": float(rec["nll"].mean()) if len(rec["nll"]) else None,
                             "top1": float(rec["top1"].float().mean()) if len(rec["top1"]) else None}) + "\n")
    return path


def load_record(directory: Path, seq: dict[str, Any]) -> dict[str, Any]:
    rec = torch.load(Path(directory) / record_name(seq["id"]), weights_only=False)
    if rec.get("format") != TEACHER_FORMAT or rec["id"] != seq["id"]:
        raise ValueError(f"teacher record mismatch for {seq['id']}")
    if seq.get("ids_sha256") and rec.get("ids_sha256") and rec["ids_sha256"] != seq["ids_sha256"]:
        raise ValueError(f"{seq['id']}: the encoding differs from the one the teacher scored")
    if not torch.equal(rec["positions"].long(), positions_of(seq)):
        raise ValueError(f"{seq['id']}: target positions differ from the teacher record")
    return rec


def done_ids(directory: Path) -> set[str]:
    path = Path(directory) / "index.jsonl"
    if not path.exists():
        return set()
    return {json.loads(ln)["id"] for ln in path.read_text().splitlines() if ln.strip()}


# ------------------------------------------------------------------------------------------------------------------------- held-out KL
def summarize_kl(per_seq: list[dict[str, Any]], *, boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    if not per_seq:
        return {"sequences": 0}
    toks = sum(r["n"] for r in per_seq)
    token_mean = sum(r["kl_sum"] for r in per_seq) / max(1, toks)
    means = sorted(r["kl_sum"] / max(1, r["n"]) for r in per_seq)
    m = sum(means) / len(means)
    sd = math.sqrt(sum((x - m) ** 2 for x in means) / max(1, len(means) - 1))
    q = lambda f: means[min(len(means) - 1, int(f * (len(means) - 1) + 0.5))]  # noqa: E731
    rng = random.Random(seed)
    bs = []
    for _ in range(boot):
        pick = [per_seq[rng.randrange(len(per_seq))] for _ in per_seq]
        bs.append(sum(r["kl_sum"] for r in pick) / max(1, sum(r["n"] for r in pick)))
    bs.sort()
    rep = sorted(k / n for r in per_seq for n, k in r.get("replies", []) if n > 0)
    rq = (lambda f: rep[min(len(rep) - 1, int(f * (len(rep) - 1) + 0.5))]) if rep else (lambda f: None)  # noqa: E731
    rm_ = sum(rep) / len(rep) if rep else None
    rsd = math.sqrt(sum((x - rm_) ** 2 for x in rep) / max(1, len(rep) - 1)) if rep else None
    return {"sequences": len(per_seq), "tokens": toks, "kl_token_mean": token_mean, "kl_seq_mean": m, "kl_seq_sd": sd,
            "kl_seq_p10": q(0.1), "kl_seq_p50": q(0.5), "kl_seq_p90": q(0.9),
            "replies": len(rep), "kl_reply_mean": rm_, "kl_reply_sd": rsd, "kl_reply_p10": rq(0.1), "kl_reply_p50": rq(0.5), "kl_reply_p90": rq(0.9),
            "games": len({r.get("game") for r in per_seq}),
            "kl_token_mean_ci95": [bs[int(0.025 * (boot - 1))], bs[int(0.975 * (boot - 1))]] if boot else None,
            "top1_agree": sum(r.get("top1_agree", 0) for r in per_seq) / max(1, toks)}


@torch.no_grad()
def heldout_kl(model, sequences: Iterable[dict[str, Any]], teacher_dir: Path, *, chunk: int = lc.CHUNK, log=None) -> dict[str, Any]:
    """Coarse KL(teacher || model) over the teacher-scored positions of ``sequences``."""
    per_seq = []
    head = lc.lm_head(model)
    for seq in sequences:
        if "error" in seq:
            continue
        rec = load_record(teacher_dir, seq)
        inputs = model_inputs(model, seq)
        h = hidden_at(model, inputs, rec["positions"].long(), chunk=chunk)
        kl = kd.coarse_kl(h, head, rec["ids"], rec["lp"])
        agree = 0
        for c in range(0, h.shape[0], kd.CHUNK):
            agree += int((head(h[c:c + kd.CHUNK]).argmax(-1).cpu() == rec["ids"][c:c + kd.CHUNK, 0].long()).sum())
        pos = rec["positions"].long()
        cuts = [0] + (torch.nonzero(pos[1:] != pos[:-1] + 1).flatten() + 1).tolist() + [len(pos)]   # reply spans = runs of positions
        replies = [[int(b - a), float(kl[a:b].sum())] for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        per_seq.append({"id": seq["id"], "game": seq.get("game"), "n": int(kl.numel()), "kl_sum": float(kl.sum()), "top1_agree": agree,
                        "replies": replies})
        if log:
            log(f"  {seq['id']}: KL {per_seq[-1]['kl_sum'] / max(1, per_seq[-1]['n']):.5f} over {per_seq[-1]['n']}")
    out = summarize_kl(per_seq)
    out["per_seq"] = per_seq
    return out


# --------------------------------------------------------------------------------------------------------------------- windows
def plan_windows(positions: torch.Tensor, *, max_window: int, margin: int) -> list[tuple[int, int, torch.Tensor]]:
    """Cover sorted hidden positions with windows [w0, w1) of at most ``max_window`` tokens: each reply span (run of consecutive positions)
    starts ``margin`` tokens early (part of its turn with grad), long spans are split, and neighbouring windows are merged while they fit.
    Returns (w0, w1, index tensor into ``positions``)."""
    pos = positions.tolist()
    spans = []
    for i, p in enumerate(pos):
        if spans and p == pos[spans[-1][1]] + 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    raw = []
    for i0, i1 in spans:
        start, last = pos[i0], pos[i1]
        w0 = max(0, start - margin)
        while True:
            w1 = min(last + 1, w0 + max_window)
            raw.append([w0, w1])
            if w1 > last:
                break
            w0 = w1
    merged: list[list[int]] = []
    for w0, w1 in raw:   # merge when the union fits and the gap is short (a long gap is cheaper as a no-grad advance)
        if merged and w1 - merged[-1][0] <= max_window and w0 - merged[-1][1] <= margin:
            merged[-1][1] = max(merged[-1][1], w1)
        else:
            merged.append([w0, w1])
    out = []
    pt = positions
    for w0, w1 in merged:
        idx = torch.nonzero((pt >= w0) & (pt < w1)).flatten()
        if len(idx):
            out.append((w0, w1, idx))
    return out


def seeded_shuffle(items: list[Any], seed: int) -> list[Any]:
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


def jsonl_log(path: Path) -> Callable[[dict[str, Any]], None]:
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(rec: dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    return write
