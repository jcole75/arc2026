#!/usr/bin/env python3
"""Watch only this port's jobs; cancel on a Spot loss or combined spend >= $19."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from launch import KEY_PREFIX, api, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(set(a.keys)) > 2 or any(not k.startswith(KEY_PREFIX) for k in a.keys):
        p.error("watch accepts at most two keys belonging to this port")
    a.out.mkdir(parents=True, exist_ok=True)
    c = api()
    while True:
        states = {k: c.job(k) for k in a.keys}
        cost = sum(v["state"].get("cost_usd", 0) for v in states.values())
        active = []
        rows = []
        for key, v in states.items():
            st = v["state"]
            sh, = st["shards"]
            write_json(a.out / (key + "-status.json"), v)
            if st["status"] not in ("done", "failed", "cancelled"):
                active.append(key)
                if cost >= 19 or sh.get("preemptions", 0) or len(sh.get("attempts", [])) > 1:
                    c.cancel(key)
                    print(json.dumps({"cancelled": key, "reason": "spend/restart guard", "combined_usd": cost}), flush=True)
            rows.append({"key": key, "status": st["status"], "cost_usd": st.get("cost_usd"),
                         "preemptions": sh.get("preemptions"), "attempts": len(sh.get("attempts", []))})
        line = json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "combined_usd": cost, "jobs": rows})
        print(line, flush=True)
        with (a.out / "watch.jsonl").open("a") as f:
            f.write(line + "\n")
        if not active:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
