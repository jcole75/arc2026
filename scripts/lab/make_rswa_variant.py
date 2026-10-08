#!/usr/bin/env python3
"""Make an R-SWA ("rolling reasoning window") serving variant of the 3090 W4A16 27B: same weights (symlinked), config with
rswa_window = W, so the patched vLLM (scripts/speed3090/patch_vllm030.py) lets the 16 full-attention layers see the whole
prompt plus only the last W generated tokens. The 48 linear-attention layers keep their full-history state as always.
usage: make_rswa_variant.py W [--base DIR] [--dst DIR]   (default base: the 3090 W4A16 checkpoint; dst: <base>-rswa<W>)
Any Qwen3.5/3.8 checkpoint works as base (e.g. the Kaggle NVFP4 one): rswa_window is set at the top level and in
text_config. Files are symlinked: in docker, mount the base directory at the same path as on the host.
"""
import argparse, json, os

ap = argparse.ArgumentParser(); ap.add_argument("W", type=int)
ap.add_argument("--base", default="/home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8"); ap.add_argument("--dst", default=None)
a = ap.parse_args(); W = a.W; BASE = a.base.rstrip("/"); DST = a.dst or f"{BASE}-rswa{W}"
os.makedirs(DST, exist_ok=True)
for f in os.listdir(BASE):
    if f != "config.json" and not os.path.exists(os.path.join(DST, f)):
        os.symlink(os.path.join(BASE, f), os.path.join(DST, f))
cfg = json.load(open(os.path.join(BASE, "config.json")))


def setw(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "rswa_window":
                o[k] = W
            else:
                setw(v)
setw(cfg)                      # update any existing rswa_window (e.g. a variant used as base)
cfg["rswa_window"] = W         # where the patched ModelConfig reads it
if isinstance(cfg.get("text_config"), dict):
    cfg["text_config"]["rswa_window"] = W
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=2)
print(DST, json.dumps(cfg).count(f'"rswa_window": {W}'), "rswa_window keys set")
