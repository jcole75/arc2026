"""
Author: Claude Opus 5.5; qwen_only rehearsal test by Claude Fable 5.1 Medium; NVARC-first rehearsal and --tail
    synth build tests by Claude Opus 5.5 Medium
Date: 12-October-2026, 16-October-2026
PURPOSE: End-to-end tests of hybrid_driver.py on a laptop, zero GPU time: a fake NVARC (writes NVARC-shaped
    candidate files, or hangs) and a fake Qwen server stand in for the two engines; stages last seconds instead
    of hours. Direct thinking (the default, 13-Oct; fake_direct_server.py and the long-thinking notebook's real
    cells): the merge rule task by task (a natural answer takes NVARC's unsure second slot, a forced one does
    not), which tasks Qwen is given and in what order, and the commit-run check. Program writing
    (ARC2_QWEN_MODE=synth, arc2/synth/fake_server.py): both orders, the hard stop of a hung stage, a server
    that never comes up, and the check mode. The qwen_only rehearsal (16-Oct): a program pass then direct thinking on
    one fake server, the landing scorer's timeline and per-phase summary, and the notebook's GPU guard. The NVARC-first
    rehearsal with the program-pass tail (NVARC scored as it lands, Qwen only on NVARC's blank or unsure tasks) and
    the --tail synth build's settings.
    Run: ARC_TEST_PY=~/.venvs/casmi26/bin/python python3 test_hybrid.py
    (ARC_TEST_PY must have numpy, as the Kaggle image does.)
SRP/DRY check: Pass - tests only.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_hybrid import longthink_cells  # noqa: E402
SYNTH = HERE.parent / "synth"
PY = os.environ.get("ARC_TEST_PY", sys.executable)

FAKE_NVARC = r'''
import bz2, json, os, pickle, sys, time
end = float(sys.argv[sys.argv.index("--end-time") + 1])
mode = os.environ.get("FAKE_NVARC_MODE", "normal")
tasks = json.load(open(os.environ["ARC_TASKS_FILE"]))
plan = json.load(open(os.environ["FAKE_NVARC_PLAN"]))
out = os.environ["ARC2_NVARC_OUT"]
os.makedirs(out, exist_ok=True)
if mode == "hang":
    while True:
        time.sleep(1)
for t in tasks:
    if time.time() > end:
        break
    time.sleep(0.2)
    for i, spec in enumerate(plan.get(t, [])):
        guesses = []
        for grid, n in spec:
            for k in range(n):
                guesses.append({"solution": grid, "beam_score": 0.1, "score_aug": [0.1, 0.2]})
        if guesses:
            with bz2.BZ2File(os.path.join(out, f"{t}_{i}.aug0"), "w") as fh:
                pickle.dump(guesses, fh)
print("fake nvarc done", flush=True)
'''


def flip(g):
    return [r[::-1] for r in g]


def make_task(marker, seed):
    rows = [marker, [seed % 10, 0, 1, 2], [3, (seed + 1) % 10, 0, 4]]
    train = []
    for k in range(2):
        g = [[(v + k) % 10 for v in r] for r in rows]
        g[0] = marker
        train.append({"input": g, "output": flip(g)})
    test_in = [list(r) for r in rows]
    return {"train": train, "test": [{"input": test_in}]}, [flip(test_in)]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def setup(d: Path, hidden=True):
    """Tasks: A Qwen right + NVARC sure right; B Qwen wrong + NVARC sure right; C Qwen wrong + NVARC unsure,
    right answer second; D Qwen right + NVARC blank; E Qwen fixed in round 2 + NVARC unsure wrong."""
    work, data = d / "work", d / "data"
    (work / "synth").mkdir(parents=True)
    data.mkdir()
    for f in ["__init__.py", "client.py", "feedback.py", "qwen_render.py", "sandbox.py", "solver.py", "runner.py",
              "fake_server.py"]:
        shutil.copy(SYNTH / f, work / "synth" / f)
    for f in ["hybrid_driver.py", "qwen_direct.py", "fake_direct_server.py"]:
        shutil.copy(HERE / f, work / f)
    (work / "qwen_cells").mkdir()
    for name, text in longthink_cells().items():
        (work / "qwen_cells" / name).write_text(text)
    (work / "fake_nvarc.py").write_text(FAKE_NVARC)
    markers = {"A": [1, 2, 3, 4], "B": [8, 1, 8, 1], "C": [8, 1, 8, 1], "D": [1, 2, 3, 4], "E": [5, 6, 7, 8]}
    ch, sol = {}, {}
    for k, (t, m) in enumerate(markers.items()):
        ch[f"task{t}"], sol[f"task{t}"] = make_task(m, k)
    wrong = lambda t: [[9, 9], [9, 9]]  # noqa: E731
    right = lambda t: sol[t][0]  # noqa: E731
    plan = {"taskA": [[(right("taskA"), 8), (wrong("taskA"), 1)]],
            "taskB": [[(right("taskB"), 8), (wrong("taskB"), 1)]],
            "taskC": [[(wrong("taskC"), 2), ([[1]], 3), (right("taskC"), 2), ([[2]], 3)]],
            "taskE": [[(wrong("taskE"), 2), ([[3]], 3), ([[4]], 3), ([[5]], 3)]]}
    (d / "plan.json").write_text(json.dumps(plan))
    train_ids = {"trainX": ch["taskA"]}
    if hidden:
        (data / "arc-agi_test_challenges.json").write_text(json.dumps(ch))
        (data / "arc-agi_training_challenges.json").write_text(json.dumps(train_ids))
    else:
        (data / "arc-agi_test_challenges.json").write_text(json.dumps(train_ids))
        (data / "arc-agi_training_challenges.json").write_text(json.dumps(train_ids))
        (data / "arc-agi_evaluation_challenges.json").write_text(json.dumps(ch))
        (data / "arc-agi_evaluation_solutions.json").write_text(json.dumps(sol))
    return work, data, ch, sol


def run_driver(d, work, data, plan="nvarc_first", stage1=0.006, stage2=0.02, final=0.03, extra=None, timeout=240):
    port = free_port()
    env = os.environ.copy()
    env.update(ARC2_START_TS=str(time.time()), ARC2_WORK=str(work), ARC_DATA_DIR=str(data),
               ARC2_NVARC_OUT=str(d / "nvarc_out"), ARC2_PLAN=plan, FAKE_NVARC_PLAN=str(d / "plan.json"),
               ARC2_STAGE1_END_H=str(stage1), ARC2_STAGE2_END_H=str(stage2), ARC2_FINAL_H=str(final),
               ARC2_CHECK_STAGE1_END_H=str(stage1), ARC2_CHECK_STAGE2_END_H=str(stage2),
               ARC2_CHECK_FINAL_H=str(final), ARC2_NVARC_CMD=f"{PY} fake_nvarc.py --end-time {{end}}",
               ARC2_VLLM_CMD=f"{PY} -m synth.fake_server --port {port}", ARC2_QWEN_BASE=f"http://127.0.0.1:{port}",
               ARC2_SKIP_GPU_WAIT="1", ARC2_NVARC_GRACE_S="3", ARC2_MIN_NVARC_S="5", ARC2_MIN_QWEN_S="5", ARC2_STOP_NEW_MIN="0.05",
               ARC2_THINK_FIRST="300", ARC2_THINK_NEXT="200", ARC2_ANSWER_CAP="200", ARC2_TOKEN_CAP="3000",
               ARC2_ROUNDS="3", ARC2_LANES="3", ARC2_TICK_MIN="0.05", ARC2_READY_MIN="0.5", ARC2_QWEN_MODE="synth")
    env.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    env.update(extra or {})
    t0 = time.time()
    p = subprocess.run([PY, "-u", "hybrid_driver.py"], cwd=work, env=env, capture_output=True, text=True,
                       timeout=timeout)
    return p, time.time() - t0


def answers(work):
    return json.loads((work / "submission.json").read_text())


def hit(sub, sol, t):
    return sol[t][0] in (sub[t][0]["attempt_1"], sub[t][0]["attempt_2"])


def test_nvarc_first_merge():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup(d)
        p, secs = run_driver(d, work, data, "nvarc_first")
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        sub = answers(work)
        summary = json.loads((work / "hybrid_summary.json").read_text())
        expect = {"taskA": True, "taskB": True, "taskC": False, "taskD": True, "taskE": True}
        got = {t: hit(sub, sol, t) for t in ch}
        assert got == expect, (got, summary, p.stdout[-2500:])
        assert summary["merge"].get("qwen_verified", 0) >= 2, summary
        assert {f.stem for f in (work / "synth" / "tasks").glob("*.json")} == {"taskD", "taskE"}
        assert "submission written (after NVARC)" in p.stdout, p.stdout[-2000:]


def test_qwen_first_skips_verified():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup(d)
        p, secs = run_driver(d, work, data, "qwen_first", stage1=0.012, stage2=0.02)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        nv_tasks = json.loads((work / "nvarc_tasks.json").read_text())
        assert set(nv_tasks) == {"taskB", "taskC"}, nv_tasks  # A, D, E were verified by Qwen first
        sub = answers(work)
        assert hit(sub, sol, "taskB") and hit(sub, sol, "taskA") and hit(sub, sol, "taskE")


def test_hung_nvarc_is_killed_and_qwen_still_runs():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup(d)
        p, secs = run_driver(d, work, data, "nvarc_first", stage1=0.004, stage2=0.02,
                             extra={"FAKE_NVARC_MODE": "hang"})
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        assert "NVARC reached its deadline" in p.stdout and "NVARC stopped" in p.stdout, p.stdout[-2000:]
        sub = answers(work)
        assert hit(sub, sol, "taskA") and hit(sub, sol, "taskD")  # Qwen's verified answers survive


def test_server_never_ready_keeps_nvarc():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup(d)
        p, secs = run_driver(d, work, data, "nvarc_first", extra={"ARC2_VLLM_CMD": "sleep 600",
                                                                 "ARC2_READY_MIN": "0.2"})
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        assert "not ready in time" in p.stdout or "exited during start" in p.stdout, p.stdout[-2000:]
        sub = answers(work)
        assert hit(sub, sol, "taskA") and hit(sub, sol, "taskB")  # NVARC's answers are kept
        assert not hit(sub, sol, "taskD")


def test_commit_check_mode_scores():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup(d, hidden=False)
        p, secs = run_driver(d, work, data, "nvarc_first", extra={"ARC2_CHECK_TASKS": "5"})
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        summary = json.loads((work / "hybrid_summary.json").read_text())
        assert not summary["rerun"] and summary["tasks"] == 5, summary
        assert summary["points_final"] == 4.0 and summary["points_nvarc_only"] == 2.0, summary
        assert summary["qwen_score"]["verified_precision"] == 1.0, summary


def setup_direct(d: Path, hidden=True):
    """Direct thinking. A: NVARC sure and right (Qwen must not be asked). C: NVARC unsure, wrong; Qwen natural,
    right. D: NVARC blank; Qwen natural, right. E: NVARC unsure, right answer second; Qwen forced, wrong (must not
    displace it). F: NVARC unsure, both wrong; Qwen forced, right (a forced answer does not take the slot)."""
    work, data, _, _ = setup(d, hidden)
    markers = {"A": [1, 2, 3, 4], "C": [8, 1, 8, 1], "D": [1, 2, 3, 4], "E": [5, 6, 7, 8], "F": [2, 4, 6, 8]}
    ch, sol = {}, {}
    for k, (t, m) in enumerate(markers.items()):
        ch[f"task{t}"], sol[f"task{t}"] = make_task(m, k)
    W = [[9, 9], [9, 9]]
    R = {t: sol[t][0] for t in ch}
    nv = {"taskA": [[(R["taskA"], 8), (W, 1)]],
          "taskC": [[(W, 2), ([[1]], 2), ([[2]], 2), ([[3]], 2)]],
          "taskE": [[(W, 3), (R["taskE"], 2), ([[4]], 2), ([[5]], 2), ([[6]], 2)]],
          "taskF": [[(W, 3), ([[7]], 2), ([[4]], 2), ([[5]], 2), ([[6]], 2)]]}
    qw = {"taskA": {"mode": "natural", "grid": W}, "taskC": {"mode": "natural", "grid": R["taskC"]},
          "taskD": {"mode": "natural", "grid": R["taskD"]}, "taskE": {"mode": "forced", "grid": W},
          "taskF": {"mode": "forced", "grid": R["taskF"]}}
    (d / "plan.json").write_text(json.dumps(nv))
    (d / "qplan.json").write_text(json.dumps(qw))
    train_ids = {"trainX": ch["taskA"]}
    names = (["arc-agi_test_challenges.json"] if hidden else
             ["arc-agi_evaluation_challenges.json"])
    for n in names:
        (data / n).write_text(json.dumps(ch))
    if not hidden:
        (data / "arc-agi_test_challenges.json").write_text(json.dumps(train_ids))
        (data / "arc-agi_evaluation_solutions.json").write_text(json.dumps(sol))
    return work, data, ch, sol


def run_direct(d, work, data, extra=None, **kw):
    port = free_port()
    env = {"ARC2_QWEN_MODE": "direct", "ARC2_VLLM_CMD": f"{PY} fake_direct_server.py --port {port}",
           "ARC2_QWEN_BASE": f"http://127.0.0.1:{port}", "FAKE_DIRECT_PLAN": str(d / "qplan.json"),
           "FAKE_DIRECT_LOG": str(d / "asked.txt"), "ARC2_LANES": "1", "ARC2_MAX_SAMPLES": "1",
           "ARC2_STOP_NEW_MIN": "0.02"}
    env.update(extra or {})
    return run_driver(d, work, data, "nvarc_first", extra=env, **kw)


def test_direct_merge_and_order():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup_direct(d)
        p, secs = run_direct(d, work, data)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        sub = answers(work)
        got = {t: hit(sub, sol, t) for t in ch}
        summary = json.loads((work / "hybrid_summary.json").read_text())
        expect = {"taskA": True, "taskC": True, "taskD": True, "taskE": True, "taskF": False}
        assert got == expect, (got, summary, p.stdout[-2500:], (work / "qwen_direct.log").read_text()[-2500:])
        asked = (d / "asked.txt").read_text().split()
        # Blank first, then the least sure; NVARC's sure task is never asked.
        assert asked[:4] == ["taskD", "taskC", "taskE", "taskF"], asked
        assert "taskA" not in asked, asked
        assert summary["merge"].get("qwen_second") == 1 and summary["merge"].get("qwen_only") == 1, summary
        assert "submission written (Qwen so far)" in p.stdout, p.stdout[-2000:]
        # The vote code wrote only inside its own folder; the driver's file is the merge.
        assert (work / "qwen" / "submission.json").exists()


def test_direct_server_never_ready_keeps_nvarc():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup_direct(d)
        p, secs = run_direct(d, work, data, extra={"ARC2_VLLM_CMD": "sleep 600", "ARC2_READY_MIN": "0.2"})
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        sub = answers(work)
        assert hit(sub, sol, "taskA") and hit(sub, sol, "taskE") and not hit(sub, sol, "taskD")


def test_direct_commit_check():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup_direct(d, hidden=False)
        p, secs = run_direct(d, work, data, extra={"ARC2_CHECK_TASKS": "5"})
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        summary = json.loads((work / "hybrid_summary.json").read_text())
        assert not summary["rerun"] and summary["tasks"] == 5 and summary["qwen_tasks"] == 5, summary
        assert summary["points_final"] == 4.0 and summary["points_nvarc_only"] == 2.0, summary


def test_notebook_cells_end_to_end(hidden=True):
    """The built notebook's own setup and run cells, with /kaggle paths moved into a temp dir, a fake NVARC runtime
    tarball (a python that is this test's interpreter), fake NVARC and a fake model server."""
    import build_hybrid
    import tarfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup_direct(d, hidden)
        kin, kw = d / "kin", d / "kw"
        (kin / "competitions" / "arc").mkdir(parents=True)
        kw.mkdir()
        for f in data.iterdir():
            shutil.copy(f, kin / "competitions" / "arc" / f.name)
        rt = d / "rt" / "python" / "bin"
        rt.mkdir(parents=True)
        (rt / "python3").write_text(f'#!/bin/sh\nexec {PY} "$@"\n')
        (rt / "python3").chmod(0o755)
        (kin / "runtimes").mkdir()
        with tarfile.open(kin / "runtimes" / "nvarc-py311-runtime.tar.gz", "w:gz") as tf:
            tf.add(d / "rt" / "python", arcname="python")
        nb = json.loads(build_hybrid.DST.read_text())
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        src = "\n".join(cells).replace("/kaggle/working", str(kw)).replace("/kaggle/input", str(kin))
        src = src.replace('NVRT = "/tmp/nvrt"', f'NVRT = "{d / "nvrt"}"')
        port = free_port()
        env = dict(ARC2_NVARC_OUT=str(d / "nvarc_out"), FAKE_NVARC_PLAN=str(d / "plan.json"), ARC2_STAGE1_END_H="0.006",
                   ARC2_STAGE2_END_H="0.02", ARC2_FINAL_H="0.03", ARC2_NVARC_CMD=f"{PY} fake_nvarc.py --end-time {{end}}",
                   ARC2_VLLM_CMD=f"{PY} fake_direct_server.py --port {port}", ARC2_QWEN_BASE=f"http://127.0.0.1:{port}",
                   FAKE_DIRECT_PLAN=str(d / "qplan.json"), FAKE_DIRECT_LOG=str(d / "asked.txt"), ARC2_LANES="1",
                   ARC2_MAX_SAMPLES="1", ARC2_STOP_NEW_MIN="0.02", ARC2_SKIP_GPU_WAIT="1", ARC2_NVARC_GRACE_S="3",
                   ARC2_MIN_NVARC_S="5", ARC2_MIN_QWEN_S="5", ARC2_TICK_MIN="0.05", ARC2_READY_MIN="0.5",
                   ARC2_CHECK_STAGE1_END_H="0.006", ARC2_CHECK_STAGE2_END_H="0.02", ARC2_CHECK_FINAL_H="0.03",
                   ARC2_EXPECT_GPUS="0", ARC2_PLAN="nvarc_first", ARC2_REHEARSAL="0", ARC2_ATTEMPTS="2")
        # The fakes live next to the driver, as the real NVARC files do.
        prelude = "import shutil\n" + "".join(f"shutil.copy({str(work / f)!r}, {str(kw / f)!r})\n"
                                              for f in ("fake_nvarc.py", "fake_direct_server.py"))
        script = d / "nb.py"
        script.write_text(src.replace("# The driver on NVARC's runtime", prelude + "# The driver on NVARC's runtime", 1))
        full = os.environ.copy()
        full.update(env)
        full.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        p = subprocess.run([PY, str(script)], cwd=kw, env=full, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        if not hidden:
            # Commit run: the fallback stays the submission; the merged public-task answers are checked beside it.
            assert "check submission valid for 5 public tasks; points 4.0" in p.stdout, p.stdout[-2500:]
            assert "fallback submission restored" not in p.stdout, p.stdout[-2000:]
            return
        sub = json.loads((kw / "submission.json").read_text())
        got = {t: hit(sub, sol, t) for t in ch}
        assert got == {"taskA": True, "taskC": True, "taskD": True, "taskE": True, "taskF": False}, (got, p.stdout[-2000:])
        assert "NVARC runtime unpacked" in p.stdout and "fallback submission restored" not in p.stdout, p.stdout[-2000:]


def setup_rehearsal(d: Path):
    """qwen_only rehearsal on the public set (commit mode). A: a program verifies first time (direct never asked).
    C and F: the program pass writes a rotation (fails the examples, a partial); direct answers C naturally and
    right, and F forced but right, which with no NVARC in the file still counts."""
    work, data, _, _ = setup(d, hidden=False)
    markers = {"A": [1, 2, 3, 4], "C": [8, 1, 8, 1], "F": [8, 1, 8, 1]}
    ch, sol = {}, {}
    for k, (t, m) in enumerate(markers.items()):
        ch[f"task{t}"], sol[f"task{t}"] = make_task(m, k)
    R = {t: sol[t][0] for t in ch}
    qw = {"taskA": {"mode": "natural", "grid": [[9, 9], [9, 9]]}, "taskC": {"mode": "natural", "grid": R["taskC"]},
          "taskF": {"mode": "forced", "grid": R["taskF"]}}
    (d / "qplan.json").write_text(json.dumps(qw))
    (d / "plan.json").write_text(json.dumps({}))
    (data / "arc-agi_evaluation_challenges.json").write_text(json.dumps(ch))
    (data / "arc-agi_evaluation_solutions.json").write_text(json.dumps(sol))
    return work, data, ch, sol


def test_qwen_only_rehearsal():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup_rehearsal(d)
        port = free_port()
        env = {"ARC2_REHEARSAL": "1", "ARC2_VLLM_CMD": f"{PY} fake_direct_server.py --port {port}",
               "ARC2_QWEN_BASE": f"http://127.0.0.1:{port}", "FAKE_DIRECT_PLAN": str(d / "qplan.json"),
               "FAKE_DIRECT_LOG": str(d / "asked.txt"), "ARC2_LANES": "2", "ARC2_MAX_SAMPLES": "1",
               "ARC2_ATTEMPTS": "1", "ARC2_SYNTH_STOP_NEW_MIN": "0.05", "ARC2_STOP_NEW_MIN": "0.02"}
        # The solver keeps a 30 s margin before its deadline, so the program pass needs a minute of stage here.
        p, secs = run_driver(d, work, data, "qwen_only", stage1=0.025, stage2=0.045, final=0.055, extra=env)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        summary = json.loads((work / "hybrid_summary.json").read_text())
        assert summary["plan"] == "qwen_only" and summary["rehearsal"] and summary["tasks"] == 3, summary
        sub = json.loads((work / "check_submission.json").read_text())
        got = {t: hit(sub, sol, t) for t in ch}
        assert got == {"taskA": True, "taskC": True, "taskF": True}, (got, summary, p.stdout[-2500:])
        asked = (d / "asked.txt").read_text().split()
        assert "taskA" not in asked and set(asked) == {"taskC", "taskF"}, asked   # verified tasks skip direct
        reh = summary["rehearsal"]
        ph = reh["phases"]
        assert set(ph) == {"program", "direct"} and ph["program"]["right"] == 1.0 and ph["direct"]["right"] == 2.0, reh
        assert ph["program"]["right_per_hour"] > 0 and ph["direct"]["tokens"] > 0 and ph["program"]["tokens"] > 0, reh
        assert reh["program_score"]["verified_precision"] == 1.0 and reh["union_points"] == 3.0, reh
        rows = [json.loads(l) for l in (work / "timeline.jsonl").read_text().splitlines()]
        engines = {(r["engine"], r["task"]) for r in rows if not r.get("snapshot")}
        assert ("program", "taskA") in engines and ("direct", "taskC") in engines, engines
        assert any(r.get("snapshot") and r["phase"] == "direct" for r in rows), rows[-3:]
        assert "score:" in p.stdout, p.stdout[-1500:]


def test_notebook_gpu_guard():
    """The first cell stops at once when it does not see the GPUs it expects (nothing unpacked, no hour billed)."""
    import build_hybrid
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        nb = json.loads(build_hybrid.DST.read_text())
        setup_src = "".join([c for c in nb["cells"] if c["cell_type"] == "code"][0]["source"])
        before, after = setup_src.split("W = \"/kaggle/working\"", 1)
        guard = after.lstrip("\n").split("\n\n", 1)[0]          # the paragraph right after W: the GPU guard
        assert "wrong accelerator" in guard, guard
        head = before + guard + "\nprint('GUARD PASSED')\n"
        (d / "nvidia-smi").write_text("#!/bin/sh\necho 'GPU 0: NVIDIA L4'\n")
        (d / "nvidia-smi").chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{d}:{env['PATH']}"
        p = subprocess.run([PY, "-c", head], env=env, capture_output=True, text=True, timeout=60)
        assert p.returncode != 0 and "wrong accelerator" in (p.stdout + p.stderr), (p.stdout, p.stderr)
        env["ARC2_EXPECT_GPUS"] = "1"
        p = subprocess.run([PY, "-c", head], env=env, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0 and "GUARD PASSED" in p.stdout, (p.stdout, p.stderr)


def test_nvarc_first_rehearsal_program_tail():
    """Commit run on the public set with ARC2_REHEARSAL=1, NVARC first and the program pass as the tail. Same five
    tasks as test_nvarc_first_merge: A and B are NVARC-sure (Qwen must not touch them), C sure-but-wrong (share 0.3,
    so not unsure: stays wrong), D blank, E unsure; Qwen's verified programs fix D and E."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, data, ch, sol = setup(d, hidden=False)
        p, secs = run_driver(d, work, data, "nvarc_first", stage1=0.006, stage2=0.03, final=0.04,
                             extra={"ARC2_REHEARSAL": "1", "ARC2_ATTEMPTS": "1"})
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        summary = json.loads((work / "hybrid_summary.json").read_text())
        assert summary["tasks"] == 5 and summary["rehearsal"], summary
        sub = json.loads((work / "check_submission.json").read_text())
        got = {t: hit(sub, sol, t) for t in ch}
        assert got == {"taskA": True, "taskB": True, "taskC": False, "taskD": True, "taskE": True}, (got, summary)
        assert {f.stem for f in (work / "synth" / "tasks").glob("*.json")} == {"taskD", "taskE"}, p.stdout[-2000:]
        reh = summary["rehearsal"]
        assert set(reh["phases"]) == {"nvarc", "program"}, reh
        assert reh["phases"]["nvarc"]["right"] == 2.0 and reh["phases"]["program"]["right"] == 2.0, reh
        assert reh["union_points"] == 4.0 == summary["points_final"], (reh, summary)
        rows = [json.loads(l) for l in (work / "timeline.jsonl").read_text().splitlines()]
        assert any(r.get("engine") == "nvarc" for r in rows) and any(r.get("engine") == "program" for r in rows), rows
        assert any(r.get("snapshot") and r["phase"] == "program" and r["union_points"] == 4.0 for r in rows), rows[-3:]


def test_build_tail_synth_settings():
    """--plan nvarc_first --tail synth --rehearsal writes the program pass's caps and the rehearsal clock into the
    notebook's first cell; the default build (what the other notebook tests read) is restored afterwards."""
    import build_hybrid
    slug = "arc2-test-tail-synth"
    try:
        subprocess.run([sys.executable, "build_hybrid.py", "--owner", "scizical", "--slug", slug, "--plan",
                        "nvarc_first", "--tail", "synth", "--rehearsal", "--hours", "5.7", "--nvarc-hours", "5.0"],
                       cwd=HERE, check=True, capture_output=True)
        nb = json.loads((build_hybrid.OUT / slug / f"{slug}.ipynb").read_text())
        setup_src = "".join([c for c in nb["cells"] if c["cell_type"] == "code"][0]["source"])
        for kv in ("'ARC2_QWEN_MODE': 'synth'", "'ARC2_TOKEN_CAP': '30000'", "'ARC2_THINK_FIRST': '18000'",
                   "'ARC2_THINK_NEXT': '6000'", "'ARC2_ROUNDS': '4'", "'ARC2_ATTEMPTS': '1'", "'ARC2_REHEARSAL': '1'",
                   "'ARC2_CHECK_STAGE1_END_H': '5.0'", "'ARC2_CHECK_FINAL_H': '5.7'"):
            assert kv in setup_src, kv
        assert 'os.environ.setdefault("ARC2_PLAN", "nvarc_first")' in setup_src
    finally:
        shutil.rmtree(build_hybrid.OUT / slug, ignore_errors=True)
        subprocess.run([sys.executable, "build_hybrid.py", "--owner", "scizical", "--plan", "nvarc_first"], cwd=HERE,
                       check=True, capture_output=True)


def test_notebook_cells_commit_run():
    test_notebook_cells_end_to_end(hidden=False)


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.0f}s)", flush=True)
        except Exception:
            bad += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
