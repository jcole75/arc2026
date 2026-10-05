#!/usr/bin/env python3
"""Copy fine-tuned MTP tensors (mtp.*) into a serving checkpoint (our NVFP4 27B keeps mtp.* in BF16).

Source: a stitched verifier checkpoint from `speculators stitch-mtp` (sharded safetensors with an index).
Target: symlinked shards, shards that held mtp.* rewritten without them, and a new shard `model-mtp-finetuned.safetensors` that holds the
replacement mtp.* tensors; the index points mtp.* there. Shapes and dtypes must match the target's.

usage: splice_mtp.py --source STITCHED_DIR --target NVFP4_DIR --out NEW_DIR
"""
import argparse, json, os, shutil

from safetensors import safe_open
from safetensors.torch import save_file


def tensors(d, keys):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for shard in sorted({idx[k] for k in keys}):
        with safe_open(os.path.join(d, shard), "pt") as f:
            for k in keys:
                if idx[k] == shard:
                    out[k] = f.get_tensor(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True); ap.add_argument("--target", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_idx = json.load(open(os.path.join(a.target, "model.safetensors.index.json")))
    s_map = json.load(open(os.path.join(a.source, "model.safetensors.index.json")))["weight_map"]
    keys = sorted(k for k in t_idx["weight_map"] if k.startswith("mtp."))
    missing = [k for k in keys if k not in s_map]
    if missing:
        raise SystemExit(f"source lacks {missing[:5]}")
    new, old = tensors(a.source, keys), tensors(a.target, keys)
    for k in keys:
        if new[k].shape != old[k].shape:
            raise SystemExit(f"shape mismatch {k}: {tuple(new[k].shape)} vs {tuple(old[k].shape)}")
        new[k] = new[k].to(old[k].dtype).contiguous()
    delta = {k: float((new[k].float() - old[k].float()).norm() / (old[k].float().norm() + 1e-9)) for k in keys}
    os.makedirs(a.out, exist_ok=True)
    # vLLM reads every tensor in each shard, so shards holding old mtp.* tensors are rewritten without them.
    mtp_shards = {t_idx["weight_map"][k] for k in keys}
    for name in os.listdir(a.target):
        dst = os.path.join(a.out, name)
        if name == "model.safetensors.index.json" or os.path.exists(dst):
            continue
        if name in mtp_shards:
            with safe_open(os.path.join(a.target, name), "pt") as f:
                rest = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("mtp.")}
                meta = f.metadata() or {"format": "pt"}
            if rest:
                save_file(rest, dst, metadata=meta)
            for k in rest:
                t_idx["weight_map"][k] = name
        else:
            os.symlink(os.path.join(os.path.abspath(a.target), name), dst)
    save_file(new, os.path.join(a.out, "model-mtp-finetuned.safetensors"), metadata={"format": "pt"})
    for k in keys:
        t_idx["weight_map"][k] = "model-mtp-finetuned.safetensors"
    json.dump(t_idx, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=2)
    print(json.dumps({"replaced": len(keys), "max_rel_change": max(delta.values()), "rel_change": delta}, indent=1))


if __name__ == "__main__":
    main()
