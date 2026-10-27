#!/usr/bin/env python3
"""Pull the per-task pass/fail table (ARC-AGI-2 public eval, one column per reasoning tier) from an arcprize.org results
page and report it against a target list (default panel_v60). NOTE 10-27: the table is client-rendered; plain HTTP returns no
table (this script then exits). Use the browser instead (document.querySelector("main").innerText) and save the JSON by hand;
see data/external/arcprize_*_public_eval.json.
Usage: arcprize_task_table.py SLUG [--targets panel_v60.json] [--out data/external/arcprize_<slug>.json]
Example slugs: deepseek-v4-flash-0731, zai-glm-5-3-flash, dots3-note-preview, qwen3-8-27b"""
import argparse
import html
import json
import re
import sys
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("slug")
ap.add_argument("--targets", default="flashnext_vllm/jobs/fnx_acc_k340/harness/panel_v60.json")
ap.add_argument("--out")
a = ap.parse_args()
url = f"https://arcprize.org/results/{a.slug}"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (arc2026 desk read)"})
page = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
text = html.unescape(re.sub(r"<[^>]+>", "\n", page))
m = re.search(r"VERIFIED SCORES(.*?)TASKS", text, re.S)
tiers = re.findall(r"\n\s*(Max|XHigh|High|Medium|Low|None)\s*\n", m.group(1)) if m else []
sec = text.split("ARC-AGI-2 PUBLIC EVAL", 1)[1].split("ARC-AGI-1 PUBLIC EVAL", 1)[0]
rows = {}
for t, marks in re.findall(r"\n\s*([0-9a-f]{8})\s*\n((?:\s*[✓✗]\s*\n){2,6})", sec):
    ms = re.findall(r"[✓✗]", marks)
    rows[t] = {tier: ms[i] == "✓" for i, tier in enumerate(tiers[:len(ms)])}
if not rows:
    sys.exit(f"no task table found at {url}")
counts = {tier: sum(r.get(tier, False) for r in rows.values()) for tier in tiers}
print(f"{a.slug}: {len(rows)} public-eval tasks; solved per tier {counts}")
targets = json.load(open(a.targets))
tasks = sorted({it[0] if isinstance(it, (list, tuple)) else it["task"] for it in targets})
outs = len(targets)
for tier in tiers:
    solved = [t for t in tasks if rows.get(t, {}).get(tier)]
    n_out = sum(1 for it in targets if (it[0] if isinstance(it, (list, tuple)) else it["task"]) in solved)
    print(f"  {tier:6s}: {len(solved):2d} / {len(tasks)} panel tasks  (= {n_out} of the {outs} panel outputs if every test of a solved task counts)")
if a.out:
    json.dump({"source": url, "tiers": tiers, "public_eval_counts": counts, "tasks": rows}, open(a.out, "w"), indent=0)
    print("wrote", a.out)
