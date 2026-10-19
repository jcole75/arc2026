#!/usr/bin/env python3
"""Concept-level retrieval check on ConceptARC (16 concepts x ~11 tasks, leave-one-out).

Unlike rat_retrieval_check.py (same-generator = near-duplicate matching), a hit here means the
nearest *different* task shares the query's concept, which is the similarity a novel ARC-2 task
could actually exploit. Embeds each task once per test input (first test input by default).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CONCEPT = "/media/jcole75/8T/arc-dataset-collection-main/arc-dataset-collection-main/dataset/ConceptARC/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["t5", "t5gemma2"], default="t5")
    ap.add_argument("--model", default="/media/jcole75/8T/arc2026-models/gcs_layerdo/codet5_large_layerdo_encoder_pt")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import rat_retrieval_check as R
    tasks = []
    for f in sorted(Path(CONCEPT).glob("*/*.json")):
        t = json.loads(f.read_text())
        tasks.append({"concept": f.parent.name, "name": f.stem,
                      "task": {"train": t["train"], "test": t["test"][:1]}})
    if args.encoder == "t5":
        from src.modules.grid_utils import makeprompt
        E = R.embed([makeprompt(x["task"]) for x in tasks], args.model, args.max_len, args.batch, "cuda")
    else:
        from src.modules.t5gemma_numeric_encoding import build_digits_holdout_prompt
        E = R.embed_t5gemma2([build_digits_holdout_prompt(x["task"]) for x in tasks], args.model, args.adapter,
                             args.max_len, args.batch, "cuda")
    lab = np.array([x["concept"] for x in tasks])
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, axis=1)[:, :5]
    counts = {c: int((lab == c).sum()) for c in set(lab)}
    res = {"top1": float(np.mean(lab[top[:, 0]] == lab)),
           "top5_any": float(np.mean([(lab[r] == lab[i]).any() for i, r in enumerate(top)])),
           "top5_precision": float(np.mean(lab[top] == lab[:, None])),
           "chance_top1": float(np.mean([(counts[c] - 1) / (len(tasks) - 1) for c in lab])),
           "per_concept_top1": {c: float(np.mean(lab[top[lab == c, 0]] == c)) for c in sorted(counts)},
           "tasks": len(tasks), "concepts": len(counts)}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "CONCEPT_RESULT.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
