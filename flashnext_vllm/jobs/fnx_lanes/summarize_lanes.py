#!/usr/bin/env python3
"""Table of a downloaded fnx_lanes / fnx_speed run: per config the KV pool, lanes, resident decode tok/s, per-lane
rate and step time, plus the engine log's steady decode with every lane resident (a cross-check of the window).

Usage: summarize_lanes.py DOWNLOAD_DIR [--md]   (DOWNLOAD_DIR as written by `arc3jobs.py download`)
"""
import json
import re
import sys
from pathlib import Path

ENGINE = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                    r"Running: (\d+) reqs, Waiting: (\d+) reqs")


def engine_steady(log: Path, streams: int):
    """Mean engine-reported generation tok/s over pure-decode log lines with every stream resident."""
    vals = []
    for line in log.read_text(errors="replace").splitlines():
        m = ENGINE.search(line)
        # pure decode: every stream running, none waiting, no prefill in the 10 s interval
        if m and float(m.group(1)) == 0 and int(m.group(3)) >= streams and int(m.group(4)) == 0 and float(m.group(2)) > 0:
            vals.append(float(m.group(2)))
    return round(sum(vals) / len(vals), 1) if vals else None


def rows(root: Path):
    for summ in sorted(root.rglob("summary.json")):
        try:
            s = json.loads(summ.read_text())
        except ValueError:
            continue
        levels = s.get("levels") or {}
        pool = s.get("kv_tokens")
        for key, lv in levels.items():
            streams = int(key[1:])
            w = lv.get("window") or {}
            tok = w.get("gen_tok_s")
            logs = sorted(summ.parent.glob("server*.log"))
            yield {
                "run": summ.parent.name, "dp": s.get("dp", 1), "pool": ",".join(map(str, pool or [])),
                "lanes": streams, "tok_s": tok, "per_lane": round(tok / streams, 1) if tok else None,
                "step_ms": round(1000 * streams / tok, 1) if tok else None,
                "engine_steady": engine_steady(logs[-1], streams) if logs else None,
                "window_s": w.get("seconds"), "preempt": w.get("preemptions"),
                "resident_s": lv.get("all_resident_seconds"),
            }


def main():
    root = Path(sys.argv[1])
    cols = ["run", "dp", "pool", "lanes", "tok_s", "per_lane", "step_ms", "engine_steady", "window_s", "preempt",
            "resident_s"]
    out = list(rows(root))
    if "--md" in sys.argv:
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for r in out:
            print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    else:
        for r in out:
            print(json.dumps(r))
    speed = sorted(root.rglob("speed_summary.json"))
    for p in speed:
        print(p.read_text())


if __name__ == "__main__":
    main()
