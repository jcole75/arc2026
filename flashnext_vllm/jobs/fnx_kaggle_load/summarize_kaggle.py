#!/usr/bin/env python3
"""Phase table of a kaggle_fast.py run: summarize_kaggle.py <downloaded output dir with fnx/phases.json> [...]

Times are seconds from the start of the notebook cell (the script's T0); the container started container_age_s
before that. Weight-load rows come from the loader's ARC2_FNX_LOAD markers (per rank: first plan to last done).
"""
import json
import sys
from pathlib import Path


def table(run: Path) -> str:
    p = json.loads(next(run.rglob("phases.json")).read_text())
    ev = {}
    for e in p["events"]:
        ev.setdefault(e["event"], e)
    marks = p["server"].get("load_markers", [])

    def t(name):
        return ev.get(name, {}).get("t")

    def mt(kind, agg):
        xs = [m["t_rel"] for m in marks if m["kind"] == kind]
        return agg(xs) if xs else None

    rows = [("container start -> cell start", -(ev["start"].get("container_age_s") or 0), 0.0, ""),
            ("locate inputs", 0.0, t("located"), ""),
            ("venv: tar parts into page cache (128 streams)", t("located"), t("venv_cached"),
             f"{ev.get('venv_cached', {}).get('gb')} GB"),
            ("venv: parallel tar extract", t("prefetch_started"), t("venv_ready"),
             f"{ev.get('venv_ready', {}).get('gb')} GB, {ev.get('venv_ready', {}).get('parts')} parts"),
            ("plugin wheels + caches + model dir", t("venv_ready"), t("model_dir_ready"),
             f"cache {ev.get('cache_restored', {}).get('mb', 'none')} MB"),
            ("prefetch (page cache)", t("prefetch_started"), t("prefetch_done"),
             f"{ev.get('prefetch_done', {}).get('gb')} GB at {ev.get('prefetch_done', {}).get('gb_per_s')} GB/s"),
            ("vLLM start -> first rank loading", t("server_launched"), mt("plan", min), "imports, NCCL, model init"),
            ("weights (dense + experts), all ranks", mt("plan", min), mt("main_done", max),
             f"per rank {[m.get('main_gb') for m in marks if m['kind'] == 'main_done'][:1]} GB"),
            ("PLE rows into pinned tables", mt("plan", min), mt("ple_done", max),
             f"per rank {[m.get('ple_gb') for m in marks if m['kind'] == 'ple_done'][:1]} GB"),
            ("engine init: profile, KV, warmup, graphs", mt("ple_done", max) or mt("main_done", max), t("server_ready"),
             f"vLLM says {p['server'].get('init_engine_s')} s; graphs {p['server'].get('graph_capture_s')}"),
            ("smoke completion", t("server_ready"), t("smoke_done"), ev.get("smoke_done", {}).get("completion", "")),
            ]
    out = [f"### {run.name} (mode {p['mode']}, ready {p['ready']})", "",
           "| Phase | From (s) | To (s) | Seconds | Note |", "|---|---|---|---|---|"]
    for name, a, b, note in rows:
        d = round(b - a, 1) if a is not None and b is not None else ""
        out.append(f"| {name} | {a if a is not None else ''} | {b if b is not None else ''} | {d} | {note} |")
    out.append(f"| **cell start -> smoke answered** | 0 | {t('smoke_done')} | **{t('smoke_done')}** | |")
    out.append("")
    out.append(f"vLLM log: weights {p['server'].get('weights_s')} s, model load {p['server'].get('model_load_s')} s, "
               f"lazy Triton JITs {p['server'].get('triton_jit_during_inference')}")
    return "\n".join(out)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(table(Path(d)))
        print()
