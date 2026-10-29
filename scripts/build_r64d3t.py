#!/usr/bin/env python3
"""Build arc2026-nvarc38-fnx-r64d3t-v030-20261029 (Son, 29-Oct): NVARC38 + Flash-Next D3 at T 0.6.

D3 is the stack behind the 46.81 eval120 6-h test (GDN replay + compact rejection on r64). Its timed notebook
differs from the 46.39 entry only in SETTINGS: the bundle dataset, fnx_config and the timed-test keys. Client and
runtime cells are byte-identical. So this entry is the 46.39 notebook with:
  settings   run_id; bundle_dataset sonphamorg/arc2fnx-r64d3-bundle (the exact bundler64d3 that ran 46.81, pushed
             29-Oct); fnx_config; direct_temperature 0.6 (two seeds: 83 vs 60 and 82 vs 71 of 172)
  runtime    c27_fnx_s48_runtime.client_command appends --temperature from SETTINGS (as the 28-Oct fly build)
  checksums  the runtime cell's new hash
  metadata   dataset_sources r64-bundle -> r64d3-bundle
No code-verify, no roll.

  python scripts/build_r64d3t.py
"""
import copy
import hashlib
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
BASE, SLUG = "arc2026-nvarc38-fnx-r64-v030-20261026", "arc2026-nvarc38-fnx-r64d3t-v030-20261029"
ROOT = "/kaggle/working/nvarc_opencode_l4_readable_20260922/bundle/scripts/"
RUNTIME_OLD = "    argv = with_template(_C26_CLIENT(py, bundle, panel, direct, cfg, hidden, now, deadline), bundle, cfg)\n"
RUNTIME_NEW = RUNTIME_OLD + (
    '    if cfg.get("direct_temperature") is not None:  # 28-Oct: Lattice\'s eval, 0.6 = 83 vs 60 of 172 at the default 1.0\n'
    '        argv += ["--temperature", str(cfg["direct_temperature"])]\n')
D3_CONFIG = ("stack r64d3 (REAP-256 + MTP-1, 64 lanes, GDN replay + compact rejection; s48_config.py in the bundle "
             "dataset)")


def src(c):
    return "".join(c["source"])


def set_source(c, text):
    c["source"] = text.splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None


def one(nb, pred):
    hits = [i for i, c in enumerate(nb["cells"]) if pred(src(c))]
    assert len(hits) == 1, hits
    return hits[0]


def rep(text, old, new):
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


nb = copy.deepcopy(json.loads((NB / f"{BASE}.ipynb").read_text(encoding="utf-8")))
s = one(nb, lambda t: t.lstrip().startswith("# Edit serving values here"))
st = src(nb["cells"][s])
st = rep(st, f"    'run_id': '{BASE}',\n", f"    'run_id': '{SLUG}',\n")
st = rep(st, "    'bundle_dataset': 'sonphamorg/arc2fnx-r64-bundle',\n", "    'bundle_dataset': 'sonphamorg/arc2fnx-r64d3-bundle',\n")
st = rep(st, "    'fnx_config': 'stack r64 (REAP-256 + MTP-1, 64 lanes; s48_config.py in the bundle dataset)',\n",
         f"    'fnx_config': '{D3_CONFIG}',\n")
st = rep(st, "}\nMETA = SETTINGS", "    'direct_temperature': 0.6,\n}\nMETA = SETTINGS")
set_source(nb["cells"][s], st)
r = one(nb, lambda t: t.startswith("%%writefile " + ROOT + "c27_fnx_s48_runtime.py"))
rt = rep(src(nb["cells"][r]), RUNTIME_OLD, RUNTIME_NEW)
set_source(nb["cells"][r], rt)
k = one(nb, lambda t: "INLINE_SOURCE_SHA256 = {" in t)
ck = src(nb["cells"][k])
old_hash = json.loads("{" + ck.split("INLINE_SOURCE_SHA256 = {", 1)[1].split("}", 1)[0].replace("'", '"') + "}")["scripts/c27_fnx_s48_runtime.py"]
ck = rep(ck, old_hash, hashlib.sha256(rt.split("\n", 1)[1].encode()).hexdigest())
set_source(nb["cells"][k], ck)
md = src(nb["cells"][0])
set_source(nb["cells"][0], "# NVARC38 + Flash-Next D3 (GDN replay + compact rejection) at T 0.6\n\n"
                            f"_Built 29-Oct by scripts/build_r64d3t.py from {BASE}._\n\n" + md.split("\n", 1)[1])
(NB / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
meta = json.loads((NB / f"{BASE}.kernel-metadata.json").read_text(encoding="utf-8"))
meta.update(id=meta["id"].split("/", 1)[0] + "/" + SLUG, title=SLUG, code_file=f"{SLUG}.ipynb",
            dataset_sources=[d.replace("arc2fnx-r64-bundle", "arc2fnx-r64d3-bundle") for d in meta["dataset_sources"]])
(NB / f"{SLUG}.kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("built", SLUG, len(nb["cells"]), "cells;", meta["dataset_sources"])
