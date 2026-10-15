#!/usr/bin/env python3
"""C23 reservation parser, bounded watchdog, and label-free coverage receipt."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import time


def latest_claim(text):
    """Return latest *reservation event*, ignoring ordinary ARC-3 notes."""
    claimed, event = False, None
    for line in text.splitlines():
        if "ARC-3:" not in line:
            continue
        payload = line.split("ARC-3:", 1)[1].strip()
        if re.match(r"CLAIMS GPU\b", payload, re.I):
            claimed, event = True, line
        elif (re.match(r"(?:GPU free|RELEASE|NO CLAIM)\b", payload, re.I)
              or (re.match(r"FINISH\b", payload, re.I)
                  and re.search(r"\bGPU free (?:for ARC-2\b|\()", payload, re.I))):
            claimed, event = False, line
    return claimed, event


def schedule_claimed(path):
    try:
        return latest_claim(Path(path).read_text())[0]
    except OSError:
        return True  # lost access is not a release


def coverage(targets, records):
    expected = {(str(x[0]), int(x[1])) for x in targets}
    present = {(str(r["task"]), int(r["test_index"])) for r in records
               if r.get("attempt") == 1 and isinstance(r.get("test_index"), int)
               and not r.get("error") and not r.get("skipped") and "parsed" in r}
    parsed = {(str(r["task"]), int(r["test_index"])) for r in records
              if r.get("attempt") == 1 and isinstance(r.get("test_index"), int)
              and r.get("parsed") and not r.get("error")}
    return dict(expected=len(expected), saved=len(present & expected),
                parsed=len(parsed & expected), complete=present >= expected,
                missing=sorted(expected - present),
                accuracy="unscored; solutions are not read by the GPU job")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("claimed")
    check.add_argument("schedule", type=Path)
    watch = sub.add_parser("watch")
    watch.add_argument("--schedule", type=Path, required=True)
    watch.add_argument("--pid", type=int, required=True)
    watch.add_argument("--deadline", type=float, required=True)
    watch.add_argument("--reason", type=Path, required=True)
    receipt = sub.add_parser("coverage")
    receipt.add_argument("--targets", type=Path, required=True)
    receipt.add_argument("--records", type=Path, required=True)
    receipt.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "claimed":
        raise SystemExit(0 if schedule_claimed(args.schedule) else 1)
    if args.command == "coverage":
        records = [json.loads(x) for x in args.records.read_text().splitlines() if x.strip()]
        args.output.write_text(json.dumps(coverage(json.loads(args.targets.read_text()), records), indent=2) + "\n")
        return
    parent_start = Path(f"/proc/{args.pid}/stat").read_text().split()[21]
    while True:
        try:
            if Path(f"/proc/{args.pid}/stat").read_text().split()[21] != parent_start:
                return
        except OSError:
            return
        reason = ("ARC-3 claim or unreadable schedule" if schedule_claimed(args.schedule)
                  else ("configured wall cap" if time.time() >= args.deadline else None))
        if reason:
            args.reason.write_text(reason + "\n")
            os.kill(args.pid, signal.SIGTERM)
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
