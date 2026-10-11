#!/usr/bin/env python3
"""Read-only CPU snapshot of saved GH200 runs, with compact trace summaries.

Example: collect.py --ssh ubuntu@192.222.56.189 --root RUNS --out /media/.../snapshot.json
No API requests, GPU jobs, tokens, remote files, or schedule mutations.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from score import trace_summary


def protected(path):
    if any(p.startswith("arc3-") for p in Path(path).parts):
        raise ValueError("protected arc3- path")
    return Path(path)


def capture(root):
    root = protected(root)
    snapshot = {"schema": "arc-slot-snapshot-v1", "captured_central": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                "root": str(root), "runs": {}, "nvarc": {}, "excluded": {}}
    for p in sorted(root.iterdir()):
        name = p.name
        wanted = ((name.startswith("direct_xhigh_") and ("eval120" in name or "eval90" in name))
                  or name.startswith("second_guess_")
                  or name in ("direct_xhigh_uncapped_a2_gh200_20261004", "direct_xhigh_uncapped_a2_modelsampling_gh200_20261006"))
        if not wanted or name.startswith("arc3-") or not p.is_dir():
            continue
        if "feedback" in name:
            snapshot["excluded"][name] = "privileged feedback is unavailable at inference"
            continue
        if "rft" in name:
            snapshot["excluded"][name] = "generator LoRA trained on evaluation traces; cannot undo task leakage with selector CV"
            continue
        rp = p / "records.jsonl"
        if not rp.is_file():
            snapshot["excluded"][name] = "no records at snapshot"
            continue
        item = {"records": [], "traces": {}, "files": {}}
        for filename in ("records.jsonl", "submission.json"):
            f = p / filename
            if f.is_file():
                raw = f.read_bytes()
                item["files"][filename] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                if filename.endswith("jsonl"):
                    item["records"] = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
                else:
                    item["submission"] = json.loads(raw)
        traces = p / "traces"
        digest = hashlib.sha256()
        if traces.is_dir():
            for f in sorted(traces.glob("*.json*")):
                raw = f.read_bytes()
                d = json.loads(gzip.decompress(raw) if f.suffix == ".gz" else raw)
                index = d["test_index"]
                if type(index) is not int:
                    raise ValueError("joint trace needs an explicit output adapter")
                key = f"{d['task']}:{index}:{d['attempt']}"
                if key in item["traces"]:
                    raise ValueError("duplicate trace key")
                item["traces"][key] = trace_summary(d)
                digest.update(f.name.encode() + b"\0" + hashlib.sha256(raw).digest())
        item["trace_count"] = len(item["traces"])
        item["trace_inventory_sha256"] = digest.hexdigest()
        snapshot["runs"][name] = item
    # Frozen, labelled holdout30 baseline previously used in the direct-first analysis.
    nv = root / "nvarc_ttt_r11" / "nvarc93k_t16_holdout30"
    if nv.is_dir():
        for filename in ("submission.json", "nvarc_kgmon_admission.json"):
            f = nv / filename
            raw = f.read_bytes()
            snapshot["nvarc"][filename] = json.loads(raw)
            snapshot["nvarc"].setdefault("files", {})[filename] = {"path": str(f), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return snapshot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    ap.add_argument("--ssh")
    ap.add_argument("--emit", action="store_true")
    a = ap.parse_args()
    protected(a.root)
    if a.emit:
        json.dump(capture(a.root), sys.stdout)
        return
    if not a.out:
        ap.error("--out required")
    out = protected(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.ssh:
        # Load the scorer in memory on the remote CPU; no remote writes/import installs.
        source = Path(__file__).read_text()
        scoring = Path(__file__).with_name("score.py").read_text()
        payload = ("import types, sys\n_m = types.ModuleType('score')\n"
                   f"exec({scoring!r}, _m.__dict__)\nsys.modules['score'] = _m\nexec({source!r})\n")
        import shlex
        command = "python3 - --emit --root " + shlex.quote(a.root)
        with out.with_suffix(".partial").open("w") as f:
            subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", a.ssh, command], input=payload, text=True, stdout=f, check=True, timeout=300)
        out.with_suffix(".partial").replace(out)
    else:
        out.write_text(json.dumps(capture(a.root)))
    x = json.loads(out.read_text())
    print(json.dumps({"snapshot": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                      "runs": len(x["runs"]), "trace_count": sum(r["trace_count"] for r in x["runs"].values()), "excluded": x["excluded"]}))


if __name__ == "__main__":
    main()
