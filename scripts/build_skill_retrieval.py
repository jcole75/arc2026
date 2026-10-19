#!/usr/bin/env python3
"""RAT-style skill retrieval: nearest solved/generated tasks -> the programs attached to them.

Skills (keyed by original ARC task id) carry any of:
  barc    BARC seed: concepts + description + main() solver (numpy, BARC `common` helpers)
  rearc   RE-ARC verifier: solver in the Hodel DSL
  arcgen  ARC-GEN generator: generate() producing input/output pairs (rule is readable from it)
Each skill is represented by its original task (ARC-1/ARC-2 training) plus cached ARC-GEN samples;
a query task scores a skill by max cosine similarity over those items (CodeT5 mean-pooled encoder
of the legacy makeprompt, as in the 2025 RAT). Writes retrieval.json and optional per-task markdown.

Usage: build_skill_retrieval.py --challenges <json> --out <dir> [--k 3] [--md-dir <dir>]
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
ARCGEN = Path("/home/jcole75/arc-gen/tasks")
BARC = Path("/media/jcole75/8T/arc2026-models/barc/source/seeds")
REARC = ROOT / "external" / "re-arc-2" / "re_arc" / "verifiers.py"


def _strip_header(src):
    lines = src.splitlines()
    while lines and (lines[0].startswith("#") or not lines[0].strip()):
        lines.pop(0)
    return "\n".join(lines)


def _func_src(src, name):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    return None


def load_programs():
    progs = {}
    for f in sorted(ARCGEN.glob("task_*.py")):
        g = _func_src(f.read_text(), "generate")
        if g:
            progs.setdefault(f.stem[5:], {})["arcgen"] = g
    for f in sorted(BARC.glob("*.py")):
        m = re.match(r"^([0-9a-f]{8})", f.stem)
        if not m:
            continue
        src = f.read_text()
        head = src.split("def main", 1)[0]
        concepts = re.search(r"# concepts:\n((?:#.*\n)+?)\s*\n", head)
        desc = re.search(r"# description:\n((?:#.*\n)+)", head)
        main = _func_src(src, "main")
        progs.setdefault(m.group(1), {})["barc"] = {
            "concepts": concepts.group(1).replace("#", "").strip() if concepts else "",
            "description": " ".join(l.lstrip("# ").strip() for l in desc.group(1).splitlines()) if desc else "",
            "main": main or ""}
    vsrc = REARC.read_text()
    for node in ast.parse(vsrc).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_"):
            progs.setdefault(node.name[7:], {})["rearc"] = ast.get_source_segment(vsrc, node)
    return progs


def render_md(query_id, hits, progs, max_lines=60):
    out = [f"# Programs from tasks similar to {query_id}",
           "Nearest previously-solved ARC tasks (by learned grid similarity) and the programs that solve or",
           "generate them. They are hints, not answers: the rule of this task may differ. Helpers such as",
           "`common.*`, `find_connected_components`, or DSL names (`objects`, `fill`, ...) are NOT importable",
           "here; re-implement anything you use in plain Python/numpy.", ""]
    for rank, h in enumerate(hits, 1):
        p = progs[h["skill"]]
        out.append(f"## {rank}. task {h['skill']} (similarity {h['sim']:.3f})")
        if "barc" in p:
            b = p["barc"]
            out += [f"Concepts: {b['concepts']}", f"Description: {b['description']}", "", "Solver:", "```python",
                    *b["main"].splitlines()[:max_lines], "```"]
        elif "rearc" in p:
            out += ["Solver (Hodel ARC DSL):", "```python", *p["rearc"].splitlines()[:max_lines], "```"]
        if "arcgen" in p and "barc" not in p:
            out += ["Generator (shows the rule by constructing input/output):", "```python",
                    *p["arcgen"].splitlines()[:max_lines], "```"]
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--md-dir", help="write <md-dir>/<task>/RETRIEVED.md")
    ap.add_argument("--model", default="/media/jcole75/8T/arc2026-models/gcs_layerdo/codet5_large_layerdo_encoder_pt")
    ap.add_argument("--arcgen-cache", default=str(ROOT / "work" / "rat_retrieval_check" / "arcgen_corpus_k4_s20260930.json"))
    args = ap.parse_args()
    import rat_retrieval_check as R
    from src.modules.grid_utils import makeprompt
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    progs = load_programs()
    originals = {}
    for fn in ("arc-agi-1_training_challenges.json", "arc-agi-2_training_challenges.json"):
        originals.update(json.load(open(ROOT / "data" / fn)))
    items = [(s, originals[s]) for s in progs if s in originals]
    items += [(c["skill"], c["task"]) for c in json.load(open(args.arcgen_cache)) if c["skill"] in progs]
    queries = json.load(open(args.challenges))
    qids = sorted(queries)
    overlap = set(qids) & set(progs)
    E = R.embed([makeprompt(t) for _, t in items] + [makeprompt(queries[q]) for q in qids], args.model, 4096, 4, "cuda")
    C, Q = E[:len(items)], E[len(items):]
    skills = sorted({s for s, _ in items})
    col = {s: i for i, s in enumerate(skills)}
    S = np.full((len(qids), len(skills)), -1.0)
    sims = Q @ C.T
    for j, (s, _) in enumerate(items):
        S[:, col[s]] = np.maximum(S[:, col[s]], sims[:, j])
    res = {}
    for i, q in enumerate(qids):
        order = [j for j in np.argsort(-S[i]) if skills[j] != q][: args.k]
        res[q] = [{"skill": skills[j], "sim": float(S[i, j]), "sources": sorted(progs[skills[j]])} for j in order]
        if args.md_dir:
            d = Path(args.md_dir) / q; d.mkdir(parents=True, exist_ok=True)
            (d / "RETRIEVED.md").write_text(render_md(q, res[q], progs))
    (out / "retrieval.json").write_text(json.dumps(res, indent=1))
    stats = {"skills": len(skills), "items": len(items), "queries": len(qids), "query_skill_overlap": len(overlap),
             "by_source": {k: sum(k in p for p in progs.values()) for k in ("barc", "rearc", "arcgen")}}
    (out / "STATS.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
