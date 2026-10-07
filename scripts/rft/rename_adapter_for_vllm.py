#!/usr/bin/env python3
"""Rename a PEFT adapter trained on *ForCausalLM (model.layers.*) to the Qwen3.5/3.8 checkpoint naming that vLLM
serves (model.language_model.layers.*). Without this vLLM loads the adapter but applies nothing (verified 10-07).

usage: rename_adapter_for_vllm.py --adapter DIR --out DIR
"""
import argparse, os, shutil
from safetensors.torch import load_file, save_file
ap = argparse.ArgumentParser(); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sd = load_file(os.path.join(a.adapter, "adapter_model.safetensors"))
out = {k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.", 1): v for k, v in sd.items()}
assert all(".language_model.layers." in k for k in out), "unexpected key layout"
save_file(out, os.path.join(a.out, "adapter_model.safetensors"))
shutil.copy2(os.path.join(a.adapter, "adapter_config.json"), os.path.join(a.out, "adapter_config.json"))
print(f"renamed {len(out)} tensors -> {a.out}")
