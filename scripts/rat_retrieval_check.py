#!/usr/bin/env python3
"""RAT-style retrieval sanity check: does a mean-pooled encoder embedding retrieve same-skill tasks?

Corpus: for each RE-ARC ARC-1-training generator, K synthetic tasks (3 train pairs + 1 test input).
Queries: (a) leave-one-out over the corpus; (b) the original ARC-1 training tasks vs the corpus.
Metric: top-1 / top-5 hit = a retrieved item comes from the query's own generator (skill).
Embedding: T5 encoder (codet5-large layerdo encoder export), mean over tokens of the repo's
legacy "solve: train input1 ..." prompt (src.modules.grid_utils.makeprompt), as in mindsai_rat.
"""
import argparse
import json
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "re-arc-2"))


def make_corpus(k, seed, max_cells=900):
    import re_arc.generators as G
    rng = random.Random(seed)
    items = []
    names = sorted(n for n in dir(G) if n.startswith("generate_"))
    for n in names:
        tid = n[len("generate_"):]
        fn = getattr(G, n)
        for j in range(k):
            random.seed(rng.randrange(1 << 30))
            pairs, tries = [], 0
            while len(pairs) < 4 and tries < 40:
                tries += 1
                try:
                    ex = fn(0.0, 0.5)
                except Exception:
                    continue
                gi, go = [list(r) for r in ex["input"]], [list(r) for r in ex["output"]]
                if len(gi) * len(gi[0]) > max_cells or len(go) * len(go[0]) > max_cells:
                    continue
                pairs.append({"input": gi, "output": go})
            if len(pairs) == 4:
                items.append({"skill": tid, "task": {"train": pairs[:3], "test": [{"input": pairs[3]["input"]}]}})
    return items


def make_arcgen_corpus(k, seed, max_cells=900, root="/home/jcole75/arc-gen"):
    import importlib
    sys.path.insert(0, root)
    def _timeout(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, _timeout)
    rng = random.Random(seed)
    items = []
    for f in sorted(Path(root, "tasks").glob("task_*.py")):
        tid = f.stem[len("task_"):]
        try:
            mod = importlib.import_module(f"tasks.{f.stem}")
        except Exception:
            continue
        for j in range(k):
            random.seed(rng.randrange(1 << 30))
            pairs, tries = [], 0
            while len(pairs) < 4 and tries < 40:
                tries += 1
                signal.alarm(2)  # some ARC-GEN generators can loop forever on unlucky samples
                try:
                    ex = mod.generate()
                    gi, go = [list(r) for r in ex["input"]], [list(r) for r in ex["output"]]
                except BaseException:
                    continue
                finally:
                    signal.alarm(0)
                if not gi or not go or len(gi) * len(gi[0]) > max_cells or len(go) * len(go[0]) > max_cells:
                    continue
                pairs.append({"input": gi, "output": go})
            if len(pairs) == 4:
                items.append({"skill": tid, "task": {"train": pairs[:3], "test": [{"input": pairs[3]["input"]}]}})
    return items


def embed_t5gemma2(prompts, base, adapter, max_len, batch, device):
    """Mean-pooled encoder states of the (merged) T5Gemma2 NumericChars model."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from src.modules.t5gemma_dropvision import (apply_t5gemma2_dropvision_patch, finalize_t5gemma2_dropvision_model,
                                                t5gemma2_lora_adapter_namespace_for_model)
    apply_t5gemma2_dropvision_patch(base)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base, dtype=torch.bfloat16)
    finalize_t5gemma2_dropvision_model(model)
    if adapter:
        from peft import PeftModel
        with t5gemma2_lora_adapter_namespace_for_model(model, adapter) as ap:
            model = PeftModel.from_pretrained(model, ap).merge_and_unload()
    enc_model = model.get_encoder().to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", truncation=True, max_length=max_len,
                      padding=True).to(device)
            h = enc_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def embed(prompts, model_dir, max_len, batch, device):
    import torch
    from transformers import PreTrainedTokenizerFast, T5EncoderModel
    tok = PreTrainedTokenizerFast(tokenizer_file=str(Path(model_dir) / "tokenizer.json"))
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    model = T5EncoderModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", truncation=True, max_length=max_len,
                      padding=True).to(device)
            h = model(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/media/jcole75/8T/arc2026-models/gcs_layerdo/codet5_large_layerdo_encoder_pt")
    ap.add_argument("--encoder", choices=["t5", "t5gemma2"], default="t5")
    ap.add_argument("--adapter", default=None, help="LoRA adapter for --encoder t5gemma2")
    ap.add_argument("--corpus", choices=["rearc", "arcgen"], default="rearc")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--out", default=str(ROOT / "work" / "rat_retrieval_check"))
    args = ap.parse_args()
    from src.modules.grid_utils import makeprompt
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.corpus == "rearc":
        corpus = make_corpus(args.k, args.seed)
        arc1 = json.load(open(ROOT / "data" / "arc-agi-1_training_challenges.json"))
    else:  # ARC-GEN covers ARC-1 training + most ARC-2 training; query with ARC-2 training originals
        cache = ROOT / "work" / "rat_retrieval_check" / f"arcgen_corpus_k{args.k}_s{args.seed}.json"
        if cache.is_file():
            corpus = json.loads(cache.read_text())
        else:
            corpus = make_arcgen_corpus(args.k, args.seed)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(corpus))
        arc1 = json.load(open(ROOT / "data" / "arc-agi-2_training_challenges.json"))
    skills = {c["skill"] for c in corpus}
    queries = [{"skill": t, "task": arc1[t]} for t in sorted(arc1) if t in skills]
    print(f"corpus {len(corpus)} items / {len(skills)} skills; arc1 queries {len(queries)}; gen {time.time()-t0:.0f}s", flush=True)
    if args.encoder == "t5":
        P = [makeprompt(x["task"]) for x in corpus + queries]
        EQ = embed(P, args.model, args.max_len, args.batch, "cuda")
    else:
        from src.modules.t5gemma_numeric_encoding import build_digits_holdout_prompt
        P = [build_digits_holdout_prompt(x["task"]) for x in corpus + queries]
        EQ = embed_t5gemma2(P, args.model, args.adapter, args.max_len, args.batch, "cuda")
    E, Q = EQ[:len(corpus)], EQ[len(corpus):]
    cs = np.array([c["skill"] for c in corpus])
    res = {}
    # (a) leave-one-out within corpus
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, axis=1)[:, :5]
    res["loo_top1"] = float(np.mean(cs[top[:, 0]] == cs))
    res["loo_top5"] = float(np.mean([(cs[r] == cs[i]).any() for i, r in enumerate(top)]))
    res["loo_chance_top1"] = (args.k - 1) / (len(corpus) - 1)
    # (b) original ARC-1 task -> corpus
    top = np.argsort(-(Q @ E.T), axis=1)[:, :5]
    qs = np.array([q["skill"] for q in queries])
    res["arc1_top1"] = float(np.mean(cs[top[:, 0]] == qs))
    res["arc1_top5"] = float(np.mean([(cs[r] == qs[i]).any() for i, r in enumerate(top)]))
    res["arc1_chance_top1"] = args.k / len(corpus)
    res.update(corpus=len(corpus), skills=len(skills), queries=len(queries), seconds=round(time.time() - t0))
    (out / "RESULT.json").write_text(json.dumps(res, indent=1))
    np.save(out / "corpus_emb.npy", E)
    np.save(out / "query_emb.npy", Q)
    (out / "corpus_meta.json").write_text(json.dumps([{"skill": c["skill"]} for c in corpus]))
    (out / "query_meta.json").write_text(json.dumps([q["skill"] for q in queries]))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
