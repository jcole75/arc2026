#!/usr/bin/env python3
"""Journal C19 SSH commands/transfers; use only the verified dedicated contract."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import task_c10_vast_20261012 as c10


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "upload", "pull"))
    p.add_argument("--state-dir", type=Path, default=Path("/media/jcole75/8T/arc2026-runs/task_c19_20261014/state"))
    p.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--direct", action="store_true", help="use the provider-confirmed direct SSH port")
    p.add_argument("items", nargs="+")
    args = p.parse_args()
    directory = args.state_dir / f"attempt{args.attempt}"
    receipt = json.loads((directory / "rental.json").read_text())
    verified = json.loads((directory / "ssh_verified.json").read_text())
    if verified["instance_id"] != receipt["instance_id"] or (directory / "destroyed.json").exists():
        raise RuntimeError("contract is not verified/live")
    if time.time() >= receipt["destroy_by_unix"]:
        raise RuntimeError("contract deadline reached")
    row = json.loads((directory / "provider_instance.json").read_text())
    options = ["-i", "/home/jcole75/.ssh/vast_ai_ed25519", "-o", "IdentityAgent=none",
               "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no",
               "-o", "UserKnownHostsFile=/tmp/task_c10b_known_hosts",
               "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
               "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15"]
    host, port = row["ssh_host"], row["ssh_port"]
    if args.direct:
        bindings = (row.get("ports") or {}).get("22/tcp") or []
        if not bindings or not row.get("public_ipaddr"):
            raise RuntimeError("verified provider snapshot has no direct SSH binding")
        host, port = row["public_ipaddr"], bindings[0]["HostPort"]
    target = "root@" + host
    hashes = []
    if args.action == "run":
        if len(args.items) != 1:
            p.error("run takes one quoted remote command")
        argv = ["ssh", *options, "-p", str(port), target, args.items[0]]
    elif args.action == "upload":
        if len(args.items) < 2 or not args.items[-1].startswith("/root/task_c10/"):
            p.error("upload needs local files and a /root/task_c10/ destination")
        for name in args.items[:-1]:
            path = Path(name)
            if not path.is_file() or path.name.startswith(".") or any(s in path.name.lower() for s in ("token", "credential", "id_ed25519", "id_rsa")):
                raise RuntimeError("upload only explicitly named task source/input files")
            hashes.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        argv = ["scp", *options, "-P", str(port), *args.items[:-1], target + ":" + args.items[-1]]
    else:
        if len(args.items) != 2 or not args.items[0].startswith("/root/task_c10/"):
            p.error("pull needs one /root/task_c10/ file and one local destination")
        argv = ["scp", *options, "-P", str(port), target + ":" + args.items[0], args.items[1]]
    started = time.time()
    event = {"at_utc": c10.stamp(), "argv": argv, "upload_hashes": hashes}
    with (directory / "ssh_commands.jsonl").open("a") as log:
        log.write(json.dumps({"event": "start", **event}) + "\n")
    try:
        r = subprocess.run(argv, timeout=args.timeout, capture_output=True, text=True, encoding="utf-8", errors="replace")
        event.update(seconds=time.time() - started, returncode=r.returncode,
                     stdout=r.stdout, stderr=r.stderr)
    except subprocess.TimeoutExpired as error:
        def decoded(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        event.update(seconds=time.time() - started, returncode=124, error="timeout",
                     stdout=decoded(error.stdout), stderr=decoded(error.stderr))
        raise
    finally:
        with (directory / "ssh_commands.jsonl").open("a") as log:
            log.write(json.dumps({"event": "finish", **event}) + "\n")
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
