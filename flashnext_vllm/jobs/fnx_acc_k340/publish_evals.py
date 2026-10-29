#!/usr/bin/env python3
"""Publish a scored fnx_acc_k340 download to the team's eval-runs pages on arc.markbarney.net (/team/arc2-evals).

Reads <download>/traces.json (score_acc.py), the box's events and summary, the public eval challenges and solutions,
and Jack's per-output solve table (docs/experiments/unsolved_puzzles_20261019.md: the Flash-Next column becomes each
row's refSolved/refRuns). Builds one accuracy run (the runs API, apiVersion 2: arc2026 docs/RUNS_API.md) and one
trace per output that has a trace, and sends them through the runs API client (arc2026 tools/arc2runs/arc2runs.py):
  PUT /api/team/arc2-evals/machine/runs/<key>                 (X-ARC2-Eval-Token)
  PUT /api/team/arc2-evals/machine/runs/<key>/traces/<task_i>
The token is read from a file and never printed. --dry-run validates and writes the documents under
<download>/publish/ instead; `python arc2runs.py publish <download>/publish` sends that folder as it is.

  python jobs/fnx_acc_k340/publish_evals.py <download> --key arc2fnx-acc-t30-k340-1021 [--arm int4] [--cost 9.1] [--dry-run]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

JACK = Path(r"D:\codex-work\arc2026")
sys.path.insert(0, os.environ.get("ARC2RUNS_DIR", str(JACK / "tools" / "arc2runs")))
import arc2runs as R  # noqa: E402
REFERENCE = {"targets30": [{"label": "GH200 Flash-Next prune25 (SGLang NVFP4)", "solved": 16, "outputs": 30},
                           {"label": "GH200 prune25, seed 2", "solved": 16, "outputs": 30},
                           {"label": "GH200 unpruned Flash-Next NVFP4 (vLLM)", "solved": 18, "outputs": 30},
                           {"label": "GH200 27B NVFP4", "solved": 17, "outputs": 30},
                           {"label": "L4 keep-384 INT4 stack (Jack's fnxacc-001)", "solved": 0, "outputs": 30}]}
KV_NAME = {"int4_per_token_head": "INT4 per token-head", "fp8_e4m3": "FP8 (e4m3)", "auto": "bf16"}


def model_for(box: dict) -> dict:
    """The model chips from the arm's summary.json (runs before the arm modifiers lack kv / mamba / moe: defaults)."""
    return {"name": "Qwen3.8 Flash-Next hybrid (W4A16 experts, FP8 PLE)", "mask": "keep340_tau (uneven, 340/512)",
            "dense": f"INT{box.get('dense_bits', 4)} (requant_dense --clip)",
            "kv": KV_NAME.get(box.get("kv", "int4_per_token_head"), box.get("kv")), "indexer": box.get("indexer", "bf16").upper(),
            "mamba": box.get("mamba_ssm", "bfloat16"), "moe": box.get("moe", "marlin"),
            "layout": "DP2 x TP2 + EP4, vLLM 0.30", "lanes": box.get("lanes", 34)}


def ref_rates(doc: Path) -> dict:
    """{"task_i": (solved, runs)} from the Flash-Next column of Jack's unsolved-puzzles table."""
    out = {}
    for line in doc.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*([0-9a-f]{8}):(\d+)\s*\|([^|]*)\|([^|]*)\|\s*(\d+)/(\d+)\s*\|", line)
        if m:
            out[f"{m.group(1)}_{m.group(2)}"] = (int(m.group(5)), int(m.group(6)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("download", type=Path)
    ap.add_argument("--key", required=True, help="the box job's client key; also the page's URL key")
    ap.add_argument("--arm", default="int4")
    ap.add_argument("--title")
    ap.add_argument("--cost", type=float)
    ap.add_argument("--notes", default="")
    ap.add_argument("--created", help="UTC start of the box (default: now)")
    ap.add_argument("--author", default="son")
    ap.add_argument("--question", help="what the run asks")
    ap.add_argument("--verdict", help="the one-line answer")
    ap.add_argument("--site", default="https://arc.markbarney.net")
    ap.add_argument("--token-file", type=Path, default=Path(r"D:\codex-work\arc2-jobs-keys\arc2-eval-upload.token"))
    ap.add_argument("--challenges", type=Path, default=JACK / "data/arc-agi-2_evaluation_challenges.json")
    ap.add_argument("--solutions", type=Path, default=JACK / "data/arc-agi-2_evaluation_solutions.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    scored = json.loads((a.download / "traces.json").read_text())[a.arm]
    ch, sol = json.loads(a.challenges.read_text()), json.loads(a.solutions.read_text())
    refs = ref_rates(JACK / "docs/experiments/unsolved_puzzles_20261019.md")
    box = json.loads((a.download / f"acc_{a.arm}" / "summary.json").read_text())
    panel = box.get("panel", "targets30")
    created = a.created or R.now_utc()

    rows, traces = [], []
    for r in scored["rows"]:
        ok = f"{r['task']}_{r['test_index']}"
        rs, rn = refs.get(ok, (None, None))
        rows.append({"outputKey": ok, "task": r["task"], "testIndex": r["test_index"], "ran": r["ran"],
                     "finish": r.get("finish"), "completionTokens": r.get("completion_tokens"),
                     "promptTokens": r.get("prompt_tokens"), "seconds": r.get("seconds"), "parsed": r.get("parsed", False),
                     "correct": r.get("correct", False), "sameShape": r.get("same_shape"), "cellsWrong": r.get("cells_wrong"),
                     "testShape": r["test_shape"], "reasoningChars": r.get("reasoning_chars"), "hasTrace": "trace" in r,
                     "refSolved": rs, "refRuns": rn, **({"error": r["error"]} if r.get("error") else {})})
        if "trace" in r:
            t, i = r["task"], r["test_index"]
            traces.append({"apiVersion": R.API_VERSION, "key": a.key, "outputKey": ok, "task": t, "testIndex": i,
                           "finish": r.get("finish"),
                           "usage": {"prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens")},
                           "train": ch[t]["train"], "testInput": ch[t]["test"][i]["input"], "expected": sol[t][i],
                           "answer": r.get("grid"), "reasoning": r["trace"].get("reasoning") or "",
                           "content": r["trace"].get("content") or ""})
    s = scored["summary"]
    whole = box.get("whole_run") or {}
    run = R.accuracy_run(
        a.key, a.title or f"Flash-Next keep-340 {a.arm} · {panel}", rows,
        summary={"outputs": s["outputs"], "ran": s["ran"], "solved": s["solved"], "parsed": s["parsed"],
                 "stop": s["stop"], "length": s["length"], "nearMiss": s["near_miss_le5pct"],
                 "genTokS": s.get("gen_tok_s"), "clientSeconds": s.get("client_seconds"),
                 "kvUsageMax": whole.get("kv_usage_max"), "preemptions": whole.get("preemptions")},
        createdAt=created, author=a.author, question=a.question, verdict=a.verdict, model=model_for(box),
        env=box.get("extra_env") or None,
        panel={"name": panel, "outputs": s["outputs"],
               "note": "30 smallest eval120 outputs in the client's order (Jack's targets30.json)"
               if panel == "targets30" else "every output of data/arc2_holdout30_task_ids.json"},
        box={"job": a.key, "costUsd": a.cost, "service": "arc2-jobs", "machine": "4x L4 Spot"},
        client={"name": "direct_arm.py (Jack's)", "effort": "xhigh", "maxTokens": 65536, "attempts": 1,
                "seed": 20261021, "chainTests": True},
        reference=REFERENCE.get(panel, []), notes=a.notes or None, tags=["fnx_acc_k340", a.arm])

    problems = R.validate(run) + [p for t in traces for p in R.validate_trace(t, a.key)]
    if a.dry_run or problems:
        out = a.download / "publish"
        out.mkdir(exist_ok=True)
        (out / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
        for t in traces:
            (out / f"trace_{t['outputKey']}.json").write_text(json.dumps(t), encoding="utf-8")
        big = max((len(json.dumps(t)) for t in traces), default=0)
        for problem in problems:
            print("problem:", problem)
        print(f"{'INVALID' if problems else 'dry run ok'}: run doc {len(json.dumps(run)) // 1024} KiB, "
              f"{len(traces)} traces, largest {big // 1024} KiB -> {out}")
        return 1 if problems else 0
    page = R.Client(site=a.site, token_file=a.token_file).publish(run, traces)
    print(f"{len(traces)} traces sent; page: {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
