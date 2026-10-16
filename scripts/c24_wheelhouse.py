#!/usr/bin/env python3
"""Create offline hashes/metadata from C24 wheels; never upload or use a GPU."""
import argparse
from email.parser import Parser
import hashlib
import json
from pathlib import Path
import zipfile


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def prepare(root, final=False):
    wheels, lines, versions = {}, [], {}
    for f in sorted((root / "wheels").glob("*.whl")):
        with zipfile.ZipFile(f) as z:
            name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
            meta = Parser().parsestr(z.read(name).decode())
        pkg, version = meta["Name"], meta["Version"]
        key = pkg.lower().replace("_", "-")
        if key in versions:
            raise ValueError("ambiguous wheel versions for " + key)
        versions[key] = version
        digest = sha(f)
        wheels[f.name] = dict(bytes=f.stat().st_size, sha256=digest, package=pkg, version=version)
        lines.append(f"{pkg}=={version} --hash=sha256:{digest}\n")
    required = {"sglang": "0.5.21", "torch": "2.13.0+cu130", "flash-attn-4": "4.0.0b35"}
    if final:
        required["flash-attn"] = "2.8.3.post2"
        if not (root / "fa2-build-receipt.json").exists() or not (root / "cpu-validation.json").exists():
            raise ValueError("FA2 build/CPU validation receipts required before finalization")
    for pkg, version in required.items():
        if versions.get(pkg) != version:
            raise ValueError(f"missing exact {pkg} {version}: {versions.get(pkg)}")
    (root / "requirements-offline.lock").write_text("".join(lines))
    manifest = dict(format="arc-c24-wheelhouse-v1", python="3.12", cuda="13.0", platform="linux-x86_64",
                    driver_minimum="580.65.06", target_sm="8.9", device_verified=False,
                    minimum_glibc=(json.loads((root / "cpu-validation.json").read_text())["minimum_glibc"]
                                   if final else "2.34"),
                    status="cpu-validated-device-unverified" if final else "incomplete-fa2-pending",
                    files=wheels, versions=versions, total_wheel_bytes=sum(v["bytes"] for v in wheels.values()))
    (root / "c24-wheelhouse-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    dataset = dict(id="jcole75/c24-sglang-0-5-21-cu130-py312-sm89", title="C24 SGLang 0.5.21 CUDA13.0 Python3.12 SM89 wheels",
                   licenses=[{"name": "other"}], description="Offline stock SGLang and CUDA13.0 dependencies plus source-built FA2 for Torch2.13/SM89. Includes package licenses and provenance. CPU checks only; owner must run the device canary. No model weights, prompts, credentials, or run outputs.")
    (root / "dataset-metadata.json").write_text(json.dumps(dataset, indent=2) + "\n")
    print(json.dumps(dict(root=str(root), wheels=len(wheels), bytes=manifest["total_wheel_bytes"],
                         gib=manifest["total_wheel_bytes"] / 2**30, status=manifest["status"]), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    prepare(a.root, a.final)
