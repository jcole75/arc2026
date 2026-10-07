#!/usr/bin/env python3
"""Make an R-SWA ("rolling reasoning window") serving variant of the 3090 W4A16 27B: same weights (symlinked), config with
rswa_window = W, so the patched vLLM (scripts/speed3090/patch_vllm030.py) lets the 16 full-attention layers see the whole
prompt plus only the last W generated tokens. The 48 linear-attention layers keep their full-history state as always.
usage: make_rswa_variant.py W   ->  /home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8-rswa<W>
"""
import json, os, sys

W = int(sys.argv[1]); BASE = "/home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8"
REF = BASE + "-rswa8192"; DST = f"{BASE}-rswa{W}"
os.makedirs(DST, exist_ok=True)
for f in os.listdir(BASE):
    if f != "config.json" and not os.path.exists(os.path.join(DST, f)):
        os.symlink(os.path.join(BASE, f), os.path.join(DST, f))
cfg = json.load(open(os.path.join(REF, "config.json")))   # carries rswa_window in the three places the patches read


def setw(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "rswa_window":
                o[k] = W
            else:
                setw(v)
setw(cfg)
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=2)
print(DST, json.dumps(cfg).count(f'"rswa_window": {W}'), "rswa_window keys set")
