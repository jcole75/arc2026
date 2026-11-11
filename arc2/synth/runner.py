"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: Run the program-writing solver over many ARC tasks against one model server: several lanes
    in parallel (the server batches them), a queue that gives every task its first attempt before any
    task gets a second, a stop-new-work time and a hard deadline, one atomically written JSON file per
    task (so a crash or a kill loses nothing finished), and a summary. With solutions given it scores
    the run by Kaggle's rule and reports how often a verified program was right (its precision).
    Used for local measurement now (CLI below) and imported by the Kaggle notebook later.
    Run: python3 -m arc2.synth.runner --challenges C.json --solutions S.json --ids-file ids.txt \
             --base http://127.0.0.1:1234 --model arc2-qwen27 --lanes 2 --minutes 600 --out DIR
SRP/DRY check: Pass - scheduling, storage and scoring; the per-task loop is solver.py.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
import zlib
from pathlib import Path

from .client import Client
from .solver import SolveConfig, solve


def atomic_json(value, target) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(value, fh, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _key(g) -> str:
    return json.dumps(g, separators=(",", ":"))


def task_answers(attempts: list, n_test: int) -> tuple[list, list]:
    """Per test input: up to two grids, ranked verified programs first (by how many attempts produced
    the grid), then the best partial programs. Also returns each grid's label (verified / partial)."""
    out, labels = [], []
    for i in range(n_test):
        score: dict[str, tuple] = {}
        grids: dict[str, list] = {}
        for a in attempts:
            b = a.get("best")
            if not b or not b.get("test_outputs") or i >= len(b["test_outputs"]):
                continue
            g = b["test_outputs"][i]
            if g is None:
                continue
            k = _key(g)
            grids[k] = g
            v = 1 if a.get("verified") else 0
            old = score.get(k, (0, 0, 0, 0.0))
            score[k] = (old[0] + v, old[1] + 1, max(old[2], b["n_pass"] / max(1, b["n_train"])),
                        max(old[3], b["acc"]))
        ranked = sorted(score, key=lambda k: score[k], reverse=True)[:2]
        out.append([grids[k] for k in ranked])
        labels.append(["verified" if score[k][0] else "partial" for k in ranked])
    return out, labels


class Run:
    def __init__(self, challenges: dict, ids: list, client: Client, cfg: SolveConfig, out_dir: str,
                 lanes: int = 4, attempts: int = 2, deadline: float | None = None,
                 stop_new_at: float | None = None, sandbox_python: str | None = None, log=print):
        self.ch, self.ids, self.client, self.cfg = challenges, list(ids), client, cfg
        self.out = Path(out_dir)
        self.lanes, self.attempts = lanes, attempts
        self.deadline = deadline or (time.time() + 10 ** 7)
        # Default: stop starting work ten minutes before the deadline, or a tenth of the run if shorter.
        self.stop_new_at = stop_new_at or (self.deadline - min(600.0, 0.1 * max(0.0, self.deadline - time.time())))
        self.sandbox_python, self.log = sandbox_python, log
        self.lock = threading.Lock()
        self.state: dict[str, dict] = {}
        self.server_gone = False
        for t in self.ids:
            f = self.out / "tasks" / f"{t}.json"
            self.state[t] = json.loads(f.read_text()) if f.exists() else {"task": t, "attempts": [],
                                                                         "verified": False}
        self.running: dict[str, int] = {t: 0 for t in self.ids}

    def _next_job(self):
        # First attempts for every task (in the given order) before any second attempt.
        with self.lock:
            if self.server_gone or time.time() > self.stop_new_at:
                return None
            for k in range(self.attempts):
                for t in self.ids:
                    st = self.state[t]
                    if st["verified"] or self.running[t]:
                        continue
                    if len(st["attempts"]) == k:
                        self.running[t] += 1
                        return t, k
            return None

    def _finish(self, t: str, rec: dict) -> None:
        with self.lock:
            st = self.state[t]
            st["attempts"].append(rec)
            st["verified"] = st["verified"] or rec["verified"]
            st["answers"], st["labels"] = task_answers(st["attempts"], len(self.ch[t]["test"]))
            st["tokens"] = sum(a["tokens"] for a in st["attempts"])
            self.running[t] -= 1
            if rec["status"] == "server_gone":
                self.server_gone = True
            atomic_json(st, self.out / "tasks" / f"{t}.json")

    def _lane(self, lane: int) -> None:
        while True:
            job = self._next_job()
            if job is None:
                return
            t, k = job
            rec = solve(self.ch[t], self.client, self.cfg, seed=zlib.crc32(f"{t}:{k}".encode()) % 100000,
                        deadline=self.deadline, sandbox_python=self.sandbox_python, task_id=t)
            rec["attempt"] = k
            self._finish(t, rec)
            self.log(f"[synth] {t} attempt {k + 1}: {rec['status']} rounds {rec['rounds']} tokens {rec['tokens']} "
                     f"best {rec['best']['n_pass'] if rec['best'] else '-'}/{len(self.ch[t]['train'])} "
                     f"{rec['seconds']:.0f}s | {self.time_left():.0f}s left")

    def time_left(self) -> float:
        return self.deadline - time.time()

    def go(self) -> dict:
        threads = [threading.Thread(target=self._lane, args=(i,), daemon=True) for i in range(self.lanes)]
        for th in threads:
            th.start()
        for th in threads:
            # Never wait past the deadline: requests time out on their own, a hung thread is abandoned.
            th.join(timeout=max(1, self.deadline - time.time() + 60))
        return self.state


def score(state: dict, solutions: dict) -> dict:
    """Kaggle's rule (a test output counts once, right if either of two attempts matches; each task is
    worth 1 split over its outputs) plus the precision of verified programs on attempt 1."""
    pts, n_ver, ver_right, part_right, tokens = 0.0, 0, 0, 0, 0
    for t, st in state.items():
        sols = solutions[t]
        ans = st.get("answers") or [[] for _ in sols]
        labels = st.get("labels") or [[] for _ in sols]
        tokens += st.get("tokens", 0)
        for i, truth in enumerate(sols):
            cands = ans[i] if i < len(ans) else []
            hit = truth in cands[:2]
            pts += hit / len(sols)
            if cands and labels[i] and labels[i][0] == "verified":
                n_ver += 1
                ver_right += cands[0] == truth
            elif hit:
                part_right += 1
    n = len(state)
    return {"tasks": n, "points": round(pts, 2), "pct": round(100 * pts / max(1, n), 2),
            "verified_outputs": n_ver, "verified_right": ver_right,
            "verified_precision": round(ver_right / n_ver, 3) if n_ver else None,
            "right_from_partial": part_right, "tokens": tokens,
            "tasks_verified": sum(1 for st in state.values() if st.get("verified"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions")
    ap.add_argument("--ids", default="")
    ap.add_argument("--ids-file")
    ap.add_argument("--base", default="http://127.0.0.1:1234")
    ap.add_argument("--model", default="arc2-qwen27")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=600)
    ap.add_argument("--stop-new-min", type=float, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sandbox-python")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--token-cap", type=int, default=60000)
    ap.add_argument("--think-first", type=int, default=28000)
    ap.add_argument("--think-next", type=int, default=10000)
    ap.add_argument("--no-concise", action="store_true")
    ap.add_argument("--keep-thinking", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    # Jethro at 12 lanes writes ~5 tok/s a lane, so a 28k-token first round takes ~90 min; with the default hour every
    # long call timed out, was retried from scratch and ended as server_gone (12-Oct overnight run).
    ap.add_argument("--request-timeout", type=float, default=3600.0,
                    help="seconds one model call may take before it is retried")
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args()
    ch = json.loads(Path(a.challenges).read_text())
    ids = [x for x in a.ids.split(",") if x] or (Path(a.ids_file).read_text().split() if a.ids_file else sorted(ch))
    cfg = SolveConfig(effort=a.effort, max_rounds=a.rounds, token_cap=a.token_cap, think_first=a.think_first,
                      think_next=a.think_next, concise=not a.no_concise, keep_thinking=a.keep_thinking)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        atomic_json({"args": vars(a), "config": cfg.__dict__, "started": time.strftime("%Y-%m-%d %H:%M:%S UTC",
                                                                                         time.gmtime())},
                    out / "run_config.json")
        deadline = time.time() + a.minutes * 60
        run = Run(ch, ids, Client(a.base, a.model, request_timeout=a.request_timeout, retries=a.retries), cfg, a.out, lanes=a.lanes, attempts=a.attempts,
                  deadline=deadline, stop_new_at=deadline - a.stop_new_min * 60, sandbox_python=a.sandbox_python)
        state = run.go()
    else:
        state = {t: json.loads((out / "tasks" / f"{t}.json").read_text()) for t in ids
                 if (out / "tasks" / f"{t}.json").exists()}
    if a.solutions:
        res = score({t: s for t, s in state.items() if s.get("attempts")}, json.loads(Path(a.solutions).read_text()))
        atomic_json(res, out / "score.json")
        print(json.dumps(res))


if __name__ == "__main__":
    main()
