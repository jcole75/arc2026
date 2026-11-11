"""
Author: Claude Opus 5.5 (Dr. Opus, autoresearch-arena session)
Date: 13-October-2026
PURPOSE: Choose the kept token ids for the trimmed MTP draft head (draft_vocab_trim.py). Every id the model emitted
    in our recorded ARC thinking traces is kept, then the set is filled up to K with the most common plain-ASCII
    tokens. In byte-level BPE, a lower id means an earlier merge, which roughly tracks frequency. The draft only
    proposes, so a missing token costs acceptance and never correctness. Writes a sorted JSON list of ids.
    Run: python3 build_draft_vocab.py --tokenizer tokenizer.json --traces 'runs/corpus24s/traces/*.json.gz' \
             --k 16384 --out draft_vocab_16k.json
SRP/DRY check: Pass - id selection only; the patch that uses the list is draft_vocab_trim.py.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE's byte -> printable-character map (Qwen uses the same scheme)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def ascii_token_ids(tokenizer_json: str) -> list[int]:
    """Ids of tokens whose bytes are all printable ASCII or whitespace, lowest id first."""
    tok = json.load(open(tokenizer_json))
    vocab = tok["model"]["vocab"]
    dec = {v: k for k, v in bytes_to_unicode().items()}
    out = []
    for s, i in vocab.items():
        try:
            raw = bytes(dec[c] for c in s)
        except KeyError:
            continue
        if raw and all(32 <= b < 127 or b in (9, 10, 13) for b in raw):
            out.append(int(i))
    return sorted(out)


def trace_counts(patterns: list[str]) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for pat in patterns:
        for f in glob.glob(pat):
            d = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
            for seg in d.get("segments", []):
                c.update(seg.get("ids", []))
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--traces", action="append", default=[])
    ap.add_argument("--k", type=int, default=16384)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seen = trace_counts(a.traces)
    kept = set(seen)
    for i in ascii_token_ids(a.tokenizer):
        if len(kept) >= a.k:
            break
        kept.add(i)
    kept_l = sorted(kept)
    json.dump(kept_l, open(a.out, "w"))
    tot = sum(seen.values())
    cov = sum(v for t, v in seen.items() if t in kept) / tot if tot else 0.0
    print(f"kept {len(kept_l)} ids ({len(seen)} seen in {tot} trace tokens, coverage of trace tokens {cov:.6f}); "
          f"max id {kept_l[-1]} -> {a.out}")


if __name__ == "__main__":
    main()
