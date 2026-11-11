"""
Author: Claude Opus 5.5 (Bubba sub-agent, score-son-336g-mask)
Date: 01-October-2026
PURPOSE: Recover which original Flash-Next experts Son's per-layer "giant336g" cut kept, in original
  numbering, without downloading the model. Pruning keeps the router rows of kept experts unchanged, so
  every row of the 48 pruned routers (plus the draft-token layer's router) is matched byte-for-byte
  against the original RadixArk NVFP4 routers at the manifest's revision. Both sides are fetched by
  safetensors header + HTTP byte range (Kaggle signed URL for Son's datasets, Hugging Face for the
  original): a few hundred MB of router rows, none of the expert weights. Read-only on Son's datasets.
  Checks: every pruned row matches exactly one original row, no duplicates, order preserved, per-layer
  counts equal the manifest's num_experts_per_layer. Writes son_prune336g_kept.json.
  Usage: ~/.kaggle-venv/bin/python3.13 recover_son336g.py MANIFEST.json OUT.json [CACHE_DIR]
  Depends on: requests; ~/.kaggle/access_token (the Boss's Kaggle login on the Mini).
SRP/DRY check: Pass - same method as fetch_routers.py + the row match of 28-Sep (docs/2026-09-28-arc-expert-usage.md
  section 1), which ran on Jethro against a local copy; this one reads Son's Kaggle datasets directly and
  handles a different kept count per layer. Scoring lives in score_son336g.py.
"""
import json, os, struct, sys
import requests

MANIFEST, OUT = sys.argv[1], sys.argv[2]
CACHE = sys.argv[3] if len(sys.argv) > 3 else "/tmp/son336g/cache"
os.makedirs(CACHE, exist_ok=True)
man = json.load(open(MANIFEST))
REV = man["revision"]
HF = f"https://huggingface.co/{man['model']}/resolve/{REV}/"
TOK = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
SHARDS = {"model-bf16-00001.safetensors": "arc3-flashnext-prune336g-a-v1",
          "model-bf16-00010.safetensors": "arc3-flashnext-prune336g-b-v1",
          "model-bf16-00011.safetensors": "arc3-flashnext-prune336g-b-v1",
          "model-bf16-00012.safetensors": "arc3-flashnext-prune336g-b-v1"}
D, ROW = 2560, 2560 * 2  # router width; bytes per BF16 row


def kaggle_url(ds, fn):
    r = requests.get(f"https://www.kaggle.com/api/v1/datasets/download/sonphamorg/{ds}/{fn}",
                     headers={"Authorization": f"Bearer {TOK}"}, allow_redirects=False, timeout=60)
    assert r.status_code in (301, 302, 303, 307), (r.status_code, r.text[:300])
    return r.headers["Location"]


def rng(url, a, b):
    r = requests.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=600)
    assert r.status_code == 206 and len(r.content) == b - a, (url[:80], r.status_code, len(r.content), b - a)
    return r.content


def routers(side, url_of):
    """{name: (shape, bytes)} for every routed-expert router (main layers + draft layer) in the four shards."""
    path = f"{CACHE}/{side}_routers.json"
    if os.path.exists(path):
        meta = json.load(open(path))
        return {k: (v, open(f"{CACHE}/{side}_{k}.bin", "rb").read()) for k, v in meta.items()}
    meta, out = {}, {}
    for fn in SHARDS:
        url = url_of(fn)
        n = struct.unpack("<Q", rng(url, 0, 8))[0]
        hdr = json.loads(rng(url, 8, 8 + n))
        for k, v in hdr.items():
            # router = "<...>.mlp.gate.weight" (not shared_expert.gate_proj / shared_expert_gate)
            if not k.endswith(".mlp.gate.weight"):
                continue
            assert v["dtype"] == "BF16" and v["shape"][1] == D, (k, v)
            s, e = v["data_offsets"]
            blob = rng(url, 8 + n + s, 8 + n + e)
            assert len(blob) == v["shape"][0] * ROW
            name = k.replace("/", "_")
            open(f"{CACHE}/{side}_{name}.bin", "wb").write(blob)
            meta[name], out[name] = v["shape"], (v["shape"], blob)
    json.dump(meta, open(path, "w"))
    return out


son = routers("son", lambda fn: kaggle_url(SHARDS[fn], fn))
orig = routers("orig", lambda fn: HF + fn)
assert set(son) == set(orig), (set(son) ^ set(orig))
main = sorted(k for k in son if k.startswith("model.language_model.layers."))
extra = sorted(k for k in son if k not in main)
assert len(main) == 48, len(main)
print("routers:", len(main), "main +", extra)

kept, problems = {}, []
for k in main + extra:
    (sshape, sblob), (oshape, oblob) = son[k], orig[k]
    assert oshape[0] == 512, (k, oshape)
    index = {}
    for e in range(512):
        index.setdefault(oblob[e * ROW:(e + 1) * ROW], []).append(e)
    dup_orig = sum(1 for v in index.values() if len(v) > 1)
    ids = []
    for i in range(sshape[0]):
        hit = index.get(sblob[i * ROW:(i + 1) * ROW])
        if hit is None or len(hit) != 1:
            problems.append((k, i, hit))
            ids.append(None)
        else:
            ids.append(hit[0])
    good = [e for e in ids if e is not None]
    ordered = good == sorted(good)
    unique = len(set(good)) == len(good)
    key = k.split(".")[3] if k in main else "mtp"
    kept[key] = ids
    if not (ordered and unique and len(good) == sshape[0] and dup_orig == 0):
        problems.append((k, "ordered", ordered, "unique", unique, "matched", len(good), sshape[0], "dup_orig", dup_orig))

assert not problems, problems[:10]
counts = [len(kept[str(l)]) for l in range(48)]
assert counts == man["num_experts_per_layer"], "per-layer counts differ from the manifest"
assert len(kept["mtp"]) == man["mtp_num_experts"]
print("every row matched exactly one original row; order preserved; no duplicates")
print("kept per layer:", counts, "total", sum(counts), "mean", sum(counts) / 48, "| draft layer", len(kept["mtp"]))
json.dump({
    "source": ("router-row match of Son's per-layer cut (Kaggle sonphamorg/arc3-flashnext-prune336g-a-v1 + -b-v1) vs "
               f"{man['model']} @ {REV}; every row matched, order preserved, counts equal the manifest"),
    "mask_name_in_manifest": man["mask"], "mask_sha256": man["mask_sha256"],
    "kept_per_layer_sha_in_manifest": man["kept_per_layer_sha"],
    "num_experts_per_layer": counts, "mtp_num_experts": len(kept["mtp"]),
    "kept": kept}, open(OUT, "w"))
print("wrote", OUT)
