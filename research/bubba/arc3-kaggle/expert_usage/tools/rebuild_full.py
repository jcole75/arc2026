# Author: Claude Opus 5.5 (Bubba sub-agent, two-spark-full-flashnext-expert-count)
# Date: 28-September-2026
# PURPOSE: Rebuild the full, unpruned RadixArk/Qwen3.8-Flash-Next-NVFP4 checkpoint (revision 7b719225,
#   512 routed experts per layer) on Jethro from Son's prune384 copy plus HTTP byte-range downloads of
#   only what the prune removed. Son's pruned shards keep every surviving tensor byte-identical to the
#   original (checked 28-Sep) and renumber kept experts 0..383 in original order, so each original
#   tensor is either copied from the local pruned file (mapped through son_prune384_kept.json) or
#   fetched from Hugging Face by byte range. Headers are written verbatim from the original file, so
#   every rebuilt shard must hash to the original Git-LFS sha256; a mismatch is fatal. The n-gram (PLE)
#   shards were not touched by the prune ("files_linked") and are hard-linked after a size check.
#   Wi-Fi on the Sparks gives ~5 MB/s, so this pulls ~17 GB instead of the full ~80 GB of non-PLE files.
#   Usage: python3 rebuild_full.py SRC_DIR DST_DIR KEPT_JSON [workers]
# SRP/DRY check: Pass - checkpoint reconstruction only; reuses the byte-range approach of fetch_routers.py.
import hashlib, json, os, re, struct, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
REV = "7b719225242aacd3dbd3f9407468c2ee9a9d2594"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
SRC, DST, KEPT = sys.argv[1], sys.argv[2], sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
kept = json.load(open(KEPT))["kept"]
kept_pos = {k: {e: i for i, e in enumerate(v)} for k, v in kept.items()}
lock = threading.Lock()
stats = {"fetched": 0, "copied": 0}


def log(*a):
    with lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, headers=None, tries=8):
    for t in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120).read()
        except Exception as e:  # transient Wi-Fi / CDN errors: back off and retry
            if t == tries - 1:
                raise
            time.sleep(min(60, 2 ** t))


def rng(fn, a, b):
    d = get(BASE + fn, {"Range": f"bytes={a}-{b - 1}"})
    assert len(d) == b - a, (fn, a, b, len(d))
    with lock:
        stats["fetched"] += len(d)
    return d


def remote_header(fn):
    n = struct.unpack("<Q", rng(fn, 0, 8))[0]
    raw = rng(fn, 8, 8 + n)
    return struct.pack("<Q", n) + raw, json.loads(raw), 8 + n


class Local:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.h = json.loads(os.pread(self.fd, n, 8))
        self.b0 = 8 + n

    def read(self, name, a=0, b=None):
        s, e = self.h[name]["data_offsets"]
        b = (e - s) if b is None else b
        d = os.pread(self.fd, b - a, self.b0 + s + a)  # pread: safe across worker threads
        assert len(d) == b - a
        return d


tree = json.loads(get(f"https://huggingface.co/api/models/{REPO}/tree/{REV}?recursive=true"))
files = {f["path"]: f for f in tree if f["type"] == "file"}
local_index = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
_local_cache = {}


def local_file(fn):
    with lock:
        return _local_file(fn)


def _local_file(fn):
    if fn not in _local_cache:
        _local_cache[fn] = Local(os.path.join(SRC, fn))
    return _local_cache[fn]


EXP = re.compile(r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$")
MTP_FUSED = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(down_proj|gate_up_proj)$")


def plan_tensor(fn, name, meta):
    """Return a list of pieces, each ('L', localfile, localname, a, b) or ('R', a, b) in original-data offsets."""
    s, e = meta["data_offsets"]
    m = EXP.match(name)
    if m:
        L, E = m.group(2), int(m.group(3))
        pos = kept_pos[L].get(E)
        if pos is None:
            return [("R", s, e)]
        lname = f"{m.group(1)}{pos}{m.group(4)}"
        lf = local_file(local_index[lname])
        lm = lf.h[lname]
        assert lm["dtype"] == meta["dtype"] and lm["shape"] == meta["shape"], name
        return [("L", lf, lname, 0, e - s)]
    if MTP_FUSED.match(name):
        lf = local_file(local_index[name])
        lm = lf.h[name]
        assert meta["shape"][0] == 512 and lm["shape"][0] == 384 and lm["shape"][1:] == meta["shape"][1:], name
        row = (e - s) // 512
        pieces = []
        for r in range(512):
            p = kept_pos["mtp"].get(r)
            pieces.append(("L", lf, name, p * row, (p + 1) * row) if p is not None else ("R", s + r * row, s + (r + 1) * row))
        return pieces
    lfn = local_index.get(name)
    if lfn is not None:
        lf = local_file(lfn)
        lm = lf.h[name]
        if lm["dtype"] == meta["dtype"] and lm["shape"] == meta["shape"]:
            return [("L", lf, name, 0, e - s)]
    return [("R", s, e)]  # router rows (512 vs 384) and anything else that changed


def rebuild(fn):
    out = os.path.join(DST, fn)
    want = files[fn]["lfs"]["oid"]
    if os.path.exists(out + ".ok") and open(out + ".ok").read().strip() == want:
        return fn, "skip"
    hraw, h, b0 = remote_header(fn)
    names = sorted((k for k in h if k != "__metadata__"), key=lambda k: h[k]["data_offsets"][0])
    pieces = []
    for n in names:
        pieces += plan_tensor(fn, n, h[n])
    # Coalesce adjacent remote pieces into big range requests (gap-free runs only).
    runs, cur = [], None
    for p in pieces:
        if p[0] == "R" and cur is not None and cur[0] == "R" and cur[2] == p[1] and cur[2] - cur[1] < (64 << 20):
            cur = ("R", cur[1], p[2])
        else:
            if cur is not None:
                runs.append(cur)
            cur = p
    runs.append(cur)
    tmp = out + ".part"
    sha = hashlib.sha256()
    sha.update(hraw)
    with open(tmp, "wb") as w:
        w.write(hraw)
        for p in runs:
            if p[0] == "R":
                d = rng(fn, b0 + p[1], b0 + p[2])
            else:
                d = p[1].read(p[2], p[3], p[4])
                with lock:
                    stats["copied"] += len(d)
            sha.update(d)
            w.write(d)
    got = sha.hexdigest()
    if got != want or os.path.getsize(tmp) != files[fn]["size"]:
        raise RuntimeError(f"HASH MISMATCH {fn}: {got} != {want}")
    os.replace(tmp, out)
    open(out + ".ok", "w").write(want)
    return fn, "ok"


def main():
    os.makedirs(DST, exist_ok=True)
    # Small metadata files: always the original (config says 512 experts, index lists 512).
    for fn, f in files.items():
        if fn.endswith(".safetensors") or fn == ".gitattributes":
            continue
        p = os.path.join(DST, fn)
        if not os.path.exists(p):
            d = get(BASE + fn)
            if f.get("lfs"):
                assert hashlib.sha256(d).hexdigest() == f["lfs"]["oid"], fn
            open(p, "wb").write(d)
    # PLE shards: untouched by the prune; hard-link (same filesystem, no extra space) after size check.
    for fn in files:
        if fn.startswith("model-plefp8-"):
            src, dst = os.path.join(SRC, fn), os.path.join(DST, fn)
            assert os.path.getsize(src) == files[fn]["size"], fn
            if not os.path.exists(dst):
                os.link(src, dst)
    todo = sorted(fn for fn in files if fn.endswith(".safetensors") and not fn.startswith("model-plefp8-"))
    if os.environ.get("ONLY"):
        todo = [fn for fn in todo if fn in os.environ["ONLY"].split(",")]
    log("rebuilding", len(todo), "shards with", WORKERS, "workers")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for fn, st in ex.map(rebuild, todo):
            done += 1
            el = time.time() - t0
            log(f"{done}/{len(todo)} {fn} {st} fetched={stats['fetched']/1e9:.2f}GB copied={stats['copied']/1e9:.2f}GB "
                f"rate={stats['fetched']/max(el,1)/1e6:.1f}MB/s")
    if os.environ.get("ONLY"):
        return
    open(os.path.join(DST, "REBUILD_COMPLETE"), "w").write(
        json.dumps({"repo": REPO, "revision": REV, "shards_verified_sha256": len(todo),
                    "ple_hardlinked": sum(fn.startswith("model-plefp8-") for fn in files),
                    "fetched_bytes": stats["fetched"], "copied_bytes": stats["copied"],
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    log("COMPLETE")


if __name__ == "__main__":
    main()
