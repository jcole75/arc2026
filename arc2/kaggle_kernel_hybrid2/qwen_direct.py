"""
Author: Claude Opus 5.5 (Dr. Opus)
Date: 13-October-2026
PURPOSE: The hybrid notebook's direct-thinking Qwen client: the long-thinking notebook's own pipeline, vote and
    natural-first cells (copied unchanged from the built longthink notebook by build_hybrid.py into qwen_cells/),
    run as a child process of hybrid_driver.py against the vLLM server the driver started, on the task list the
    driver chose, until the driver's Qwen deadline. Talks to the server over HTTP only, so it runs on the notebook's
    own Python (the server has its own).
    Differences from the longthink notebook, all set here rather than by editing the cells:
      - every /kaggle/working path in the cells points into ARC2_QWEN_WORK, so the vote code never touches the
        driver's submission.json (the driver merges);
      - the server address may be moved (tests use a fake server on another port);
      - each new sample's thinking cap shrinks to what can still finish before the deadline at ARC2_LANE_TOK_S tokens
        a second a lane, so samples near the end are closed by hand instead of cut off with nothing;
      - after every finished sample the ranked grids are written to qwen_answers.json for the driver:
        {task: {"answers": [[grid, ...] per test output], "labels": [["natural" | "second" | "forced", ...]]}},
        "natural" meaning at least one sample finished thinking on its own with this grid as its first guess.
    Env: ARC2_QWEN_CELLS, ARC2_QWEN_WORK, ARC2_QWEN_TASKS (JSON {task: task}), ARC2_START_TS, ARC2_QWEN_END_TS,
    ARC2_QWEN_BASE, ARC2_LANES, ARC2_THINK_CAP, ARC2_MAX_SAMPLES, ARC2_STOP_NEW_MIN, ARC2_LANE_TOK_S, ARC2_MIN_THINK,
    ARC2_EFFORT.
SRP/DRY check: Pass - glue only; prompting, sampling, parsing and voting are the cells' own code.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

E = os.environ.get
CELLS = Path(E("ARC2_QWEN_CELLS", Path(__file__).resolve().parent / "qwen_cells"))
QWORK = Path(E("ARC2_QWEN_WORK", "/kaggle/working/qwen"))
BASE = E("ARC2_QWEN_BASE", "http://127.0.0.1:8000")
START = float(E("ARC2_START_TS", time.time()))
END = float(E("ARC2_QWEN_END_TS", time.time() + 3600))
LANES = int(E("ARC2_LANES", "16"))
THINK_CAP = int(E("ARC2_THINK_CAP", "90000"))
MAX_SAMPLES = int(E("ARC2_MAX_SAMPLES", "2"))
STOP_NEW_SEC = float(E("ARC2_STOP_NEW_MIN", "12")) * 60
LANE_TOK_S = float(E("ARC2_LANE_TOK_S", "12"))
MIN_THINK = int(E("ARC2_MIN_THINK", "6000"))
EFFORT = E("ARC2_EFFORT", "xhigh")


_WRITE_LOCK = threading.Lock()


def atomic_json(value, target: Path) -> None:
    # Lanes finish samples on their own threads; one shared temp name let two writers race (check run 13-Oct:
    # FileNotFoundError on the rename lost a sample), so writes are serialised and the temp name is per thread.
    with _WRITE_LOCK:
        tmp = target.with_name(f"{target.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(value, separators=(",", ":")))
        os.replace(tmp, target)


def main() -> None:
    QWORK.mkdir(parents=True, exist_ok=True)
    ch = json.loads(Path(E("ARC2_QWEN_TASKS")).read_text())
    chal_file = QWORK / "challenges.json"
    atomic_json(ch, chal_file)
    g = {"__name__": "arc2_qwen_cells", "__builtins__": __builtins__,
         "RUN_START_TS": START, "DEADLINE_MIN": (END - START) / 60, "RERUN": True, "RUN_MODE": "submit",
         "CHALLENGES_PATH": str(chal_file), "SOLUTIONS_PATH": None, "ARC_DATA": str(QWORK),
         "MODEL_DIR": E("ARC2_QWEN_MODEL_DIR", "")}
    for name in ("pipeline.py", "vote.py", "natural_first.py"):
        src = (CELLS / name).read_text().replace("/kaggle/working", str(QWORK))
        src = src.replace("http://127.0.0.1:8000", BASE)
        exec(compile(src, f"qwen_cells/{name}", "exec"), g)
    g.update(LANES=LANES, N_PARALLEL=LANES, THINK_CAP=THINK_CAP, MAX_SAMPLES=MAX_SAMPLES, STOP_NEW_SEC=STOP_NEW_SEC)
    g["install_natural_first"](g, ch, g["VOTE_DIR"])

    inner = g["sample_once"]

    def sample_once(tid, task, seed, think_cap=None, effort="xhigh"):
        # Room left for this sample's thinking: the time to the deadline at a lane's speed, less the answer.
        room = int((g["seconds_left"]() - 120) * LANE_TOK_S) - g["_answer_cap"](task)
        cap = max(MIN_THINK, min(think_cap or THINK_CAP, room))
        return inner(tid, task, seed, cap, effort)

    g["sample_once"] = sample_once
    out = QWORK / "qwen_answers.json"
    Base = g["Ballot"]

    class Ballot(Base):
        def __init__(self, challenges):
            super().__init__(challenges)
            # next_job breaks ties by prompt length; use the driver's order instead (NVARC blank, then least sure).
            self.plen = {t: k for k, t in enumerate(challenges)}

        def to_kaggle(self):
            sub = super().to_kaggle()
            res = {}
            with self.lock:
                for tid, task in self.ch.items():
                    if not self.done[tid]:
                        continue
                    answers, labels = [], []
                    for i in range(len(task["test"])):
                        r = self.ranked(tid, i)[:2]
                        answers.append([gr for gr, _ in r])
                        # Weights (natural-first cell): a natural first guess 1.0, a forced one 0.1, a natural
                        # sample's second guess 0.05.
                        labels.append(["natural" if w >= 1.0 else "second" if 0.04 <= w < 0.1 else "forced"
                                       for _, w in r])
                    res[tid] = {"answers": answers, "labels": labels, "samples": self.done[tid]}
            atomic_json(res, out)
            return sub

    g["Ballot"] = Ballot
    print(f"[qwen] {len(ch)} tasks, {LANES} lanes, cap {THINK_CAP}, up to {MAX_SAMPLES} samples, "
          f"{(END - time.time()) / 60:.0f} min to the deadline", flush=True)
    g["run_vote"](challenges=ch, n_parallel=LANES, think_cap=THINK_CAP, effort=EFFORT, log_every=1)
    print("[qwen] done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
