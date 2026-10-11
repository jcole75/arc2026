#!/usr/bin/env python3
"""Write single-turn prompt files for the Haiku generalization check (one per task x variant) into a directory that
holds no solutions, plus the scorer for the replies Haiku writes back.
usage: haiku_prompts.py make --variants V.json --names base,efficient --tasks ids.json --split arc1eval --dir DIR
       haiku_prompts.py score --dir DIR --split arc1eval [--tokens tokens.json]
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as DA  # noqa: E402

SPLITS = {"arc1eval": "arc-agi-1_evaluation", "arc2eval": "arc-agi-2_evaluation", "arc2train": "arc-agi-2_training"}
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["make", "score"]); ap.add_argument("--dir", required=True)
ap.add_argument("--variants"); ap.add_argument("--names"); ap.add_argument("--tasks"); ap.add_argument("--split", default="arc1eval")
ap.add_argument("--tokens", help="JSON {variant/task: subagent_tokens}")
a = ap.parse_args()
D = Path(a.dir)
CH = json.load(open(ROOT / f"data/{SPLITS[a.split]}_challenges.json"))

if a.cmd == "make":
    V = json.load(open(a.variants))
    tmpl = (ROOT / "notebooks/lab_prompts/kaggle.txt").read_text()
    for name in a.names.split(","):
        v = V[name]
        (D / "prompts" / name).mkdir(parents=True, exist_ok=True)
        DA.GRID_FORMAT = v.get("grid_format", "json")
        DA.fmt = ((lambda g: json.dumps(g, separators=(",", ":"))) if DA.GRID_FORMAT == "compact"
                  else (lambda g: "\n".join("".join(map(str, r)) for r in g)) if DA.GRID_FORMAT == "digits" else json.dumps)
        if DA.GRID_FORMAT != "json":  # the scorer reads it back (kept outside the prompt files Haiku reads)
            (D / "formats").mkdir(exist_ok=True); (D / "formats" / name).write_text(DA.GRID_FORMAT)
        for t in json.load(open(a.tasks)):
            p = DA._build_prompt(v.get("template", tmpl), CH[t], 0)
            if v.get("preamble"):
                p = p.replace("--Training Examples--", v["preamble"].strip() + "\n\n--Training Examples--", 1)
            if v.get("extra"):
                p = p.replace("Your response:", v["extra"].strip() + "\n\nYour response:")
            (D / "prompts" / name / f"{t}.txt").write_text(p)
    print("written", sorted(p.name for p in (D / "prompts").iterdir()))
else:
    SOL = json.load(open(ROOT / f"data/{SPLITS[a.split]}_solutions.json"))
    tok = json.load(open(a.tokens)) if a.tokens else {}
    for vdir in sorted((D / "replies").iterdir()):
        n = ok = chars = 0; toks = []
        ff = D / "formats" / vdir.name
        DA.GRID_FORMAT = ff.read_text().strip() if ff.exists() else "json"
        for f in sorted(vdir.glob("*.txt")):
            n += 1; text = f.read_text(); chars += len(text)
            ok += DA.parse_grid(text) == SOL[f.stem][0]
            if f"{vdir.name}/{f.stem}" in tok:
                toks.append(tok[f"{vdir.name}/{f.stem}"])
        print(f"{vdir.name:20s} n={n:3d} solved={ok:3d} reply_chars={chars:9,d}"
              + (f" mean_subagent_tokens={sum(toks) / len(toks):,.0f} (n={len(toks)})" if toks else ""))
