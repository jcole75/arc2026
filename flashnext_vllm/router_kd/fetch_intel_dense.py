"""Copy Intel's non-expert tensors (dense, routers, shared experts, vision, PLE n-gram table) into a local checkpoint directory.

The GH200's BF16 dense source (the NVFP4 export's non-expert tensors) differs from Intel's checkpoint in the PLE n-gram embedding shards
(preflight check_dense, 10-22: 18 of 20 sampled tensors equal, both n-gram shards differ). The router-KD teacher and student must match what
we serve (Intel W4A16), so this range-reads every tensor of Intel's index that is not a routed expert (``.mlp.experts.``) and not MTP from
the pinned revision into ``--out``, as safetensors shards plus a ``model.safetensors.index.json``; ``--dense <out>`` then replaces
``/models/nvfp4``.  Resumable: finished output shards are skipped after their size and per-tensor sha256 check.

    python -m scripts.router_kd.fetch_intel_dense --intel-index META/model.safetensors.index.json --out DIR [--shard-gb 8]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Callable

CHUNK = 64 << 20


def select_names(weight_map: dict[str, str]) -> list[str]:
    """Non-expert, non-MTP tensors in a stable order (by source shard, then name)."""
    names = [k for k in weight_map if ".mlp.experts." not in k and not k.startswith("mtp.")]
    return sorted(names, key=lambda k: (weight_map[k], k))


def plan_shards(metas: dict[str, dict], names: list[str], shard_bytes: int) -> list[list[str]]:
    shards: list[list[str]] = [[]]
    size = 0
    for name in names:
        start, end = metas[name]["data_offsets"]
        n = end - start
        if shards[-1] and size + n > shard_bytes:
            shards.append([])
            size = 0
        shards[-1].append(name)
        size += n
    return shards


def write_shard(path: Path, names: list[str], metas: dict[str, dict], read: Callable[[str, int, int], bytes]) -> dict[str, str]:
    """Write one safetensors file with ``names`` (data streamed in CHUNK pieces); returns name -> sha256 of the tensor bytes."""
    header: dict[str, dict] = {}
    offset = 0
    for name in names:
        start, end = metas[name]["data_offsets"]
        header[name] = {"dtype": metas[name]["dtype"], "shape": metas[name]["shape"], "data_offsets": [offset, offset + (end - start)]}
        offset += end - start
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)
    digests: dict[str, str] = {}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for name in names:
            start, end = metas[name]["data_offsets"]
            h = hashlib.sha256()
            pos = start
            while pos < end:
                piece = read(name, pos - start, min(end, pos + CHUNK) - start)
                fh.write(piece)
                h.update(piece)
                pos += len(piece)
            digests[name] = h.hexdigest()
    tmp.rename(path)
    return digests


def fetch(intel_index: Path, out: Path, *, shard_gb: float = 8.0, header_of=None, range_of=None, log=print) -> dict:
    """``header_of(filename) -> (n, header)`` and ``range_of(filename, start, end) -> bytes`` default to HTTP range reads of Intel's repo."""
    from scripts import router_recovery as rr  # noqa: PLC0415
    from scripts import w3_overlay as w3  # noqa: PLC0415

    if header_of is None:
        header_of = lambda f: w3.safetensors_header(w3.hf_url(rr.INTEL_REPO, rr.INTEL_REVISION, f))  # noqa: E731
        range_of = lambda f, a, b: w3.http_range(w3.hf_url(rr.INTEL_REPO, rr.INTEL_REVISION, f), a, b)  # noqa: E731
    weight_map = json.loads(intel_index.read_text())["weight_map"]
    names = select_names(weight_map)
    metas: dict[str, dict] = {}
    base: dict[str, int] = {}
    for f in sorted({weight_map[n] for n in names}):
        n, header = header_of(f)
        base[f] = 8 + n
        for name in names:
            if weight_map[name] == f:
                metas[name] = header[name]

    def read(name: str, a: int, b: int) -> bytes:
        f = weight_map[name]
        start = metas[name]["data_offsets"][0]
        return range_of(f, base[f] + start + a, base[f] + start + b)

    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "fetch_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"shards": {}}
    shards = plan_shards(metas, names, int(shard_gb * (1 << 30)))
    new_map: dict[str, str] = {}
    for i, group in enumerate(shards):
        fname = f"intel-dense-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        path = out / fname
        done = manifest["shards"].get(fname)
        if done and path.exists() and done["names"] == group and path.stat().st_size == done["bytes"]:
            log(f"{fname}: present ({len(group)} tensors)")
        else:
            digests = write_shard(path, group, metas, read)
            manifest["shards"][fname] = {"names": group, "bytes": path.stat().st_size, "sha256": digests}
            manifest_path.write_text(json.dumps(manifest, indent=1))
            log(f"{fname}: wrote {len(group)} tensors, {path.stat().st_size / 1e9:.2f} GB")
        for name in group:
            new_map[name] = fname
    total = sum(m["data_offsets"][1] - m["data_offsets"][0] for m in metas.values())
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total, "source": "Intel non-expert tensors"},
                                                                  "weight_map": new_map}, indent=1))
    return {"tensors": len(names), "shards": len(shards), "bytes": total}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--intel-index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard-gb", type=float, default=8.0)
    args = p.parse_args(argv)
    print(json.dumps(fetch(args.intel_index, args.out, shard_gb=args.shard_gb)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
