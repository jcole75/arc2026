#!/usr/bin/env python3
"""Verify a fresh C21 evidence archive, frozen prompts and trace integrity only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--expected-sha256", help="Expected hash read directly from the remote final archive.")
    parser.add_argument("--receipt",type=Path,help="Write a preclose verification receipt without replacing the final receipt.")
    args = parser.parse_args()
    if args.expected_sha256 and sha(args.archive) != args.expected_sha256:
        raise RuntimeError("remote/local archive SHA256 mismatch")
    args.destination.mkdir(exist_ok=False)
    with tarfile.open(args.archive) as archive:
        members = archive.getmembers()
        names = set()
        for member in members:
            path = Path(member.name)
            if (not member.isfile() or path.is_absolute() or ".." in path.parts
                    or path.parts[0] not in ("evidence", "servers", "runs")
                    or any(part in path.parts for part in ("model", "cache"))
                    or path.suffix in (".safetensors", ".pt", ".ckpt", ".gguf")
                    or member.name in names):
                raise RuntimeError("archive member fails the weight-free allowlist")
            names.add(member.name)
        archive.extractall(args.destination, filter="data")
    inputs = json.loads((args.root / "evidence/input_hashes.json").read_text())
    for name, expected in inputs.items():
        if sha(args.root / "inputs" / name) != expected:
            raise RuntimeError("frozen input hash mismatch: " + name)
    served=json.loads((args.destination / "evidence/served_input_hashes.json").read_text())
    if served != inputs:
        raise RuntimeError("remote served inputs differ from the frozen local inputs")
    challenges = json.loads((args.root / "inputs/eval120_challenges.json").read_text())
    if len(challenges) != 120 or any("output" in case for task in challenges.values() for case in task["test"]):
        raise RuntimeError("timing panel is not the frozen prompt-only eval120")
    download = json.loads((args.destination / "evidence/download_complete.json").read_text())
    weights = download["files"]
    if len(weights) != 81 or sum(row["bytes"] for row in weights) != 30890049597:
        raise RuntimeError("checkpoint completeness receipt changed")
    for row in weights:
        if row["returncode"] != 0 or row["bytes"] != row["size"] or not row.get("actual_sha256"):
            raise RuntimeError("incomplete checkpoint receipt")
        if row.get("sha256") and row["actual_sha256"] != row["sha256"]:
            raise RuntimeError("checkpoint SHA256 receipt mismatch")
    traces, invalid_traces = [], []
    for path in sorted((args.destination / "runs").rglob("*.json.gz")):
        item=dict(path=str(path.relative_to(args.destination)), bytes=path.stat().st_size, sha256=sha(path))
        try:
            with gzip.open(path, "rt") as stream:
                json.load(stream)
            traces.append(item)
        except (OSError, EOFError, ValueError) as error:
            invalid_traces.append(dict(**item,error=type(error).__name__))
    inventory = [dict(path=str(path.relative_to(args.destination)), bytes=path.stat().st_size, sha256=sha(path))
                 for path in sorted(args.destination.rglob("*")) if path.is_file()]
    receipt = dict(archive=str(args.archive), archive_bytes=args.archive.stat().st_size,
                   archive_sha256=sha(args.archive), regular_members=len(members), destination=str(args.destination),
                   input_hashes=inputs, tasks=len(challenges), test_inputs=sum(len(t["test"]) for t in challenges.values()),
                   test_labels_present=False, checkpoint_files=len(weights),
                   published_lfs_hashes=sum(bool(r.get("sha256")) for r in weights),
                   verified_checkpoint_bytes=sum(r["bytes"] for r in weights),
                   valid_gzip_json_traces=len(traces), invalid_gzip_json_traces=len(invalid_traces),
                   trace_inventory=traces, invalid_trace_inventory=invalid_traces, file_inventory=inventory)
    (args.receipt or args.root / "evidence/final_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("input_hashes", "trace_inventory", "invalid_trace_inventory", "file_inventory")}))


if __name__ == "__main__":
    main()
