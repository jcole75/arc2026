#!/usr/bin/env python3
"""Where vLLM processes spend their startup: startup_stacks.py <dir with stacks_<pid>.txt> [--frames 4]

Reads the ARC2_FNX_STARTUP_TRACE dumps (faulthandler, every 2 s) and prints, per process and dump, the innermost
frames of each busy thread (threads parked in threading / selectors / queue waits are dropped).
"""
import argparse
import re
from pathlib import Path

IDLE = re.compile(r"threading\.py|selectors\.py|queue\.py|multiprocessing/connection\.py|socket\.py|_bootstrap")


def dumps(text: str):
    """Yield (header, [threads]) per dump; a thread is a list of 'file:line func' frames, innermost first."""
    for block in text.split("Timeout (")[1:]:
        threads, cur = [], None
        for line in block.splitlines()[1:]:
            if line.startswith(("Thread 0x", "Current thread 0x")):
                cur = []
                threads.append(cur)
            elif line.strip().startswith("File ") and cur is not None:
                m = re.match(r'\s*File "(.+)", line (\d+) in (.+)', line)
                if m:
                    cur.append(f"{'/'.join(m.group(1).split('/')[-2:])}:{m.group(2)} {m.group(3)}")
        yield block.split(")", 1)[0], threads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--frames", type=int, default=4)
    a = ap.parse_args()
    for f in sorted(a.dir.glob("stacks_*.txt"), key=lambda p: p.stat().st_mtime):
        text = f.read_text(errors="replace")
        print(f"## {f.name}: {text.splitlines()[0] if text else ''}")
        last = None
        for i, (hdr, threads) in enumerate(dumps(text)):
            busy = [t for t in threads if t and not IDLE.search(t[0])]
            sig = " || ".join(" <- ".join(t[:a.frames]) for t in busy)
            if sig != last:  # print only when the picture changes
                print(f"  dump {i:3d} (~{2 * (i + 1)} s): {sig or '(idle)'}")
                last = sig


if __name__ == "__main__":
    main()
