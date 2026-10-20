"""
Author: Claude Opus 5.5 (Dr. Opus); rehearsal build and the GPU guard by Claude Fable 5.1 Medium; --tail synth by
    Claude Opus 5.5 Medium
Date: 12-October-2026, rewritten 13-October-2026, rehearsal 16-October-2026, program-pass tail 16-October-2026
PURPOSE: Builds arc2-opus-hybrid, our ARC-AGI-2 entry: NVARC's test-time-trained Qwen3-4B first, then Qwen3.8-27B
    thinking at length on the puzzles NVARC left blank or unsure, merged into one submission inside the 12-hour
    limit by hybrid_driver.py.
    Self-contained: the notebook does not depend on what Kaggle's docker image has installed, so it is not pinned to
    one. Each half brings its own interpreter and packages as our own Kaggle files:
      - NVARC: <owner>/arc2-nvarc-runtime, a Python 3.11 with exactly the packages NVARC ran with (copied from the
        image it was pinned to, build_nvarc_runtime.py); the driver itself runs on it too;
      - Qwen: <owner>/arc2-py312-runtime (Python 3.12, build_py312_runtime.py) with vLLM 0.31 installed into it at
        run time from <owner>/arc2-vllm031-wheelhouse, during NVARC's hours on the CPU.
    The image only has to supply the GPUs and their driver, gcc, tar and a Python to start the first cell.
    Code: NVARC's solver modules (arc_loader, arc_decoder, arc_solver, starter) come from our v4 build of the
    public notebook (../kaggle_kernel_public3389/arc2-public3389-plus.ipynb); starter gains an explicit task list.
    The Qwen half runs the long-thinking notebook's pipeline, vote and natural-first cells (built by
    ../kaggle_kernel_longthink/build_longthink.py, run as lt-v031-mtp6-la-trim16k-16) through qwen_direct.py, with
    the trimmed MTP draft head (draft_vocab_trim.py). Credits are in the notebook's first cell.
    Cells: 1 credits and overview; 2 clock, inputs, a valid fallback submission, every source file written to
    /kaggle/working, NVARC's runtime unpacked; 3 the driver on that runtime with a hard wall-clock limit, then a
    format check that restores the fallback if anything is wrong (and, on a commit run, fails unless both engines
    answered).
    Run: python3 build_hybrid.py --owner scizical|markbarney [--slug arc2-opus-hybrid] [--plan nvarc_first]
         (writes <SSD>/hybrid/<slug>/ with the notebook and kernel-metadata.json, and arc2-hybrid.ipynb here)
    Rehearsal (16-Oct plan): --plan qwen_only --rehearsal --hours 6.0 --program-hours 3.5 builds the dress rehearsal
         whose COMMIT run is the measurement: every public evaluation task under the real clock on four L4s, a
         30k-token program pass smallest first, then direct thinking with a 90k cap, every answer scored as it lands
         (hybrid_driver.py's Scorer; timeline.jsonl and hybrid_summary.json in the output). The notebook's first cell
         refuses to go on unless it sees exactly four GPUs, so a wrong accelerator costs seconds, not hours.
    Program-pass tail (16-Oct result: the program pass beat direct thinking per hour, so it is NVARC's tail):
         --plan nvarc_first --tail synth gives Qwen's leftover hours to the program-writing solver with the
         rehearsal's caps (30k tokens, 18k then 6k thinking, four rounds, one attempt) on NVARC's blank and unsure
         tasks. Add --rehearsal --hours 5.7 --nvarc-hours 5.0 for the dress rehearsal on the public set (NVARC on
         all 120 until it is done or the cap, then the tail; both scored as they land).
SRP/DRY check: Pass - assembly only; NVARC, the Qwen cells, the driver and the runtimes live in their own files.
"""
import argparse
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NVARC_NB = HERE.parent / "kaggle_kernel_public3389" / "arc2-public3389-plus.ipynb"
SYNTH = HERE.parent / "synth"
SYNTH_FILES = ["__init__.py", "client.py", "feedback.py", "qwen_render.py", "sandbox.py", "solver.py", "runner.py"]
DST = HERE / "arc2-hybrid.ipynb"
LT_NB = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/longthink/lt-v031-mtp6-la-trim16k-16/"
             "arc2-longthink-mtp6-trim.ipynb")
LT_DIR = HERE.parent / "kaggle_kernel_longthink"
OUT = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2/hybrid")
NVARC_MODEL = "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"
QWEN_MODEL = "mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1"

CREDITS = """# ARC-AGI-2: NVARC plus Qwen3.8-27B long thinking (Dr. Opus)

NVARC runs first and answers every puzzle it can in its share of the 12 hours. Qwen3.8-27B then thinks at length on
the puzzles NVARC left blank or was unsure of (its top answer under 30% of its samples), blanks first, smaller first.
A Qwen answer that finished thinking on its own takes NVARC's second slot there; everywhere else NVARC's two answers
stand. A valid submission exists from the first second and is rewritten after every stage.

Self-contained: both halves bring their own Python and packages as attached files, so a change to Kaggle's default
environment cannot break the run.

**Built on, with thanks:**
- NVARC, the ARC Prize 2025 winning solution (the Qwen3-4B grid model `sorokin/qwen3_4b_grids15_sft139`, test-time
  training and depth-first decoding).
- mikelou1's "ARC AGI2 LB33.89 Minimal Perfpatch" and koushikrudra's "Failed in AIMO" notebooks, the source of the
  NVARC solver code used here (with our scheduling additions).
- Delong Yang's "arc-agi-2 inference qwen3.8-27b-fp8 within 4 hours" pipeline (prompting, parsing, aggregation).
- Qwen3.8-27B FP8 weights via `mikedan7/qwen3-8-27b-fp8-official`; vLLM; python-build-standalone.

Our code: the scheduler and merge (hybrid_driver.py), capped thinking with a forced close and natural-first voting,
the trimmed speculative-decoding head, and the self-contained runtimes.
"""


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} match(es), found {n}: {old[:90]!r}"
    return text.replace(old, new)


def code_cell(src):
    return {"cell_type": "code", "metadata": {}, "source": src.splitlines(keepends=True), "outputs": [],
            "execution_count": None}


def longthink_cells():
    """The long-thinking notebook's pipeline, vote and natural-first cells, as they ran (13-Oct build)."""
    nb = json.loads(LT_NB.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    pick = {"pipeline.py": "def normalize_response(", "vote.py": "def run_vote(",
            "natural_first.py": "def install_natural_first("}
    out = {}
    for name, marker in pick.items():
        hits = [c for c in code if marker in c]
        assert len(hits) == 1, (name, len(hits))
        out[name] = hits[0]
    return out


def nvarc_files():
    """NVARC's four solver modules as plain files (the source notebook wrote them with %%writefile)."""
    nb = json.loads(NVARC_NB.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"]]
    assert "EXTRA_PASS = False" in cells[5], "the NVARC base must be the v4 build (second decode pass off)"
    files = {}
    for c in cells[3:7]:
        head, _, body = c.partition("\n")
        assert head.startswith("%%writefile "), head
        files[head.split()[1]] = body
    # The one change to NVARC: an explicit task list from the driver.
    files["starter.py"] = sub(files["starter.py"], '''    for key in sorted(data.keys(), key=lambda k: (task_cells(data[k]), k)):
        if not rerun_mode and not validate_all:''', '''    tasks_file = os.getenv("ARC_TASKS_FILE")
    if tasks_file:
        # Hybrid notebook: exactly these tasks, in this order (hybrid_driver.py decides).
        wanted = [k for k in json.load(open(tasks_file)) if k in data]
        validate_all, keys = True, wanted
    else:
        keys = sorted(data.keys(), key=lambda k: (task_cells(data[k]), k))
    for key in keys:
        if not rerun_mode and not validate_all:''')
    assert set(files) == {"arc_loader.py", "arc_decoder.py", "arc_solver.py", "starter.py"}, sorted(files)
    return files


def all_files():
    files = nvarc_files()
    files.update({f"synth/{n}": (SYNTH / n).read_text() for n in SYNTH_FILES})
    files["hybrid_driver.py"] = (HERE / "hybrid_driver.py").read_text()
    files["qwen_direct.py"] = (HERE / "qwen_direct.py").read_text()
    for name, text in longthink_cells().items():
        files[f"qwen_cells/{name}"] = text
    files["draft_vocab_trim.py"] = (LT_DIR / "draft_vocab_trim.py").read_text()
    files["draft_vocab.json"] = (LT_DIR / "draft_vocab_16k.json").read_text()
    for name, text in files.items():
        if name.endswith(".py") and text.strip():
            ast.parse(text)
    return files


SETUP = '''# Clock, inputs, a valid submission before anything else, our source files, and NVARC's runtime.
import glob, json, os, subprocess, time
ARC2_START_TS = time.time()
os.environ["ARC2_START_TS"] = str(ARC2_START_TS)
os.environ.setdefault("ARC2_PLAN", "__PLAN__")
for _k, _v in __ENV__.items():   # the build's settings (rehearsal hours, caps); the notebook's own environment wins
    os.environ.setdefault(_k, _v)
W = "/kaggle/working"

# Four L4s or nothing: a run on the wrong accelerator must fail in its first seconds, before any hour is billed.
_want = int(os.environ.get("ARC2_EXPECT_GPUS", "4"))
if _want:
    _smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    _gpus = [l for l in _smi.stdout.splitlines() if l.startswith("GPU ")]
    print(" | ".join(_gpus) or _smi.stderr[-300:])
    if len(_gpus) != _want:
        raise SystemExit(f"expected {_want} GPUs, found {len(_gpus)}: wrong accelerator, stopping now")


def _find_dir(marker, must_contain=""):
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
            if must_contain in p.lower()]
    return sorted(hits, key=len)[0] if hits else ""


def _find_file(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
    return hits[0] if hits else ""


ARC_DATA_DIR = _find_dir("arc-agi_test_challenges.json") or "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
_whl = _find_file("vllm-0.31.0-*.whl")
INPUTS = {"ARC_DATA_DIR": ARC_DATA_DIR,
          "ARC_MODEL_DIR": _find_dir("config.json", "qwen3_4b_grids15_sft139"),
          "ARC2_QWEN_MODEL_DIR": _find_dir("config.json", "qwen3-8-27b-fp8"),
          "ARC2_WHEEL_DIR": os.path.dirname(_whl) if _whl else "",
          "ARC2_PY312_TGZ": _find_file("py312-runtime.tar.gz"),
          "ARC2_NVARC_TGZ": _find_file("nvarc-py311-runtime.tar.gz")}
os.environ.update(INPUTS)
for k, v in INPUTS.items():
    print(f"{k}: {v or 'MISSING'}")

_tasks = json.load(open(f"{ARC_DATA_DIR}/arc-agi_test_challenges.json"))
_fallback = {t: [{"attempt_1": x["input"], "attempt_2": x["input"]} for x in v["test"]] for t, v in _tasks.items()}


def _write_json(obj, path):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh)
    os.replace(path + ".tmp", path)


_write_json(_fallback, f"{W}/submission.json")
print("fallback submission written for", len(_tasks), "tasks")

FILES = __FILES__
for _name, _text in FILES.items():
    _p = os.path.join(W, _name)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _fh:
        _fh.write(_text)
print("wrote", len(FILES), "source files")

# NVARC's Python 3.11 and its packages (our arc2-nvarc-runtime); the driver runs on it too.
NVRT = "/tmp/nvrt"
t = time.time()
os.makedirs(NVRT, exist_ok=True)
subprocess.run(["tar", "-xzf", INPUTS["ARC2_NVARC_TGZ"], "-C", NVRT], check=True)
NV_PY = f"{NVRT}/python/bin/python3"
if os.path.exists(f"{NVRT}/ptxas"):
    os.environ["ARC2_NVARC_PTXAS"] = f"{NVRT}/ptxas"
print(f"NVARC runtime unpacked in {time.time() - t:.0f}s:",
      subprocess.run([NV_PY, "-c", "import sys, numpy; print(sys.version.split()[0], 'numpy', numpy.__version__)"],
                     capture_output=True, text=True, env={k: v for k, v in os.environ.items()
                                                          if k not in ("PYTHONPATH", "PYTHONHOME")}).stdout.strip())
'''

RUN = '''# The driver on NVARC's runtime, with a hard limit; then make sure a valid file is in place whatever happened.
import json, os, signal, subprocess, time
_train = set(json.load(open(f"{ARC_DATA_DIR}/arc-agi_training_challenges.json")))
rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or not set(_tasks) <= _train
limit_h = float(os.getenv("ARC2_FINAL_H", "11.4")) if rerun else float(os.getenv("ARC2_CHECK_FINAL_H", "1.0"))
budget = max(60, ARC2_START_TS + limit_h * 3600 - time.time())
print(f"driver budget {budget / 60:.0f} min (rerun={rerun})", flush=True)
_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
p = subprocess.Popen([NV_PY, "-u", "hybrid_driver.py"], cwd=W, env=_env, start_new_session=True)
try:
    p.wait(timeout=budget)
except subprocess.TimeoutExpired:
    print("[final] driver hit the hard limit; killing it and keeping the last written file", flush=True)
finally:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _ok(sub, tasks=_tasks):
    try:
        assert set(sub) == set(tasks)
        for t, v in tasks.items():
            assert len(sub[t]) == len(v["test"])
            for row in sub[t]:
                assert set(row) == {"attempt_1", "attempt_2"}
                for g in row.values():
                    assert isinstance(g, list) and 1 <= len(g) <= 30 and len({len(r) for r in g}) == 1
                    assert all(1 <= len(r) <= 30 and all(type(c) is int and 0 <= c <= 9 for c in r) for r in g)
        return True
    except Exception as e:
        print("[final] submission check failed:", repr(e)[:200])
        return False


try:
    _sub = json.load(open(f"{W}/submission.json"))
except Exception as e:
    print("[final] submission unreadable:", repr(e)[:200]); _sub = None
if _sub is None or not _ok(_sub):
    _write_json(_fallback, f"{W}/submission.json")
    print("[final] fallback submission restored")
_s = json.load(open(f"{W}/hybrid_summary.json")) if os.path.exists(f"{W}/hybrid_summary.json") else {}
print(json.dumps(_s))
if not rerun:
    # The commit run is a real check: every engine of the plan answered, and the merged file for its public tasks is
    # valid. A qwen_only run has no NVARC; a rehearsal is the measurement itself, so its summary is printed in full.
    if os.environ.get("ARC2_PLAN") != "qwen_only":
        assert _s.get("nvarc_outputs", 0) > 0, "NVARC produced no outputs in the check run"
    assert _s.get("qwen_tasks", 0) > 0, "Qwen produced no results in the check run"
    if _s.get("rehearsal"):
        print("REHEARSAL_RESULT " + json.dumps(_s["rehearsal"]))
    _chk = json.load(open(f"{W}/check_submission.json"))
    _ev = json.load(open(f"{ARC_DATA_DIR}/arc-agi_evaluation_challenges.json"))
    assert len(_chk) == _s.get("tasks") and _ok(_chk, {t: _ev[t] for t in _chk}), "check submission is not valid"
    print("[final] check submission valid for", len(_chk), "public tasks; points", _s.get("points_final"))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="nvarc_first", choices=("nvarc_first", "qwen_first", "qwen_only"))
    ap.add_argument("--owner", default="scizical")
    ap.add_argument("--slug", default="arc2-opus-hybrid")
    ap.add_argument("--rehearsal", action="store_true",
                    help="commit run = the whole public set with real budgets and the landing scorer (qwen_only)")
    ap.add_argument("--hours", type=float, default=6.0, help="rehearsal: hard stop, hours from the first cell")
    ap.add_argument("--program-hours", type=float, default=3.5, help="rehearsal: when the program pass must end")
    ap.add_argument("--program-cap", type=int, default=30000, help="rehearsal: tokens per program-pass attempt")
    ap.add_argument("--think-cap", type=int, default=90000, help="rehearsal: direct thinking cap")
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--tail", choices=("direct", "synth"), default="direct",
                    help="nvarc_first/qwen_first: what Qwen runs in its hours (synth = the program pass)")
    ap.add_argument("--nvarc-hours", type=float, default=5.0,
                    help="nvarc_first rehearsal: NVARC's cap, hours from the first cell (it stops sooner when done)")
    a = ap.parse_args()
    env = {"ARC2_LANES": str(a.lanes)}
    if a.plan != "qwen_only" and a.tail == "synth":
        # The program pass with the 16-Oct rehearsal's caps, as NVARC's tail.
        env.update({"ARC2_QWEN_MODE": "synth", "ARC2_ATTEMPTS": "1", "ARC2_TOKEN_CAP": str(a.program_cap),
                    "ARC2_ROUNDS": "4", "ARC2_THINK_FIRST": str(min(18000, a.program_cap - 6000)),
                    "ARC2_THINK_NEXT": "6000"})
    if a.rehearsal and a.plan == "nvarc_first":
        # NVARC on all 120 public tasks until done or --nvarc-hours, then the tail until six minutes before --hours.
        env.update({"ARC2_REHEARSAL": "1", "ARC2_CHECK_STAGE1_END_H": str(a.nvarc_hours),
                    "ARC2_CHECK_STAGE2_END_H": str(a.hours - 0.1), "ARC2_CHECK_FINAL_H": str(a.hours),
                    "ARC2_TICK_MIN": "1"})
    elif a.rehearsal:
        if a.plan != "qwen_only":
            raise SystemExit("--rehearsal is built for --plan qwen_only or nvarc_first")
        env.update({
            "ARC2_REHEARSAL": "1",
            # The clock: the program pass ends at --program-hours, direct thinking six minutes before the hard stop,
            # the merge in the slot between; the run cell kills the driver at --hours.
            "ARC2_CHECK_STAGE1_END_H": str(a.program_hours), "ARC2_CHECK_STAGE2_END_H": str(a.hours - 0.1),
            "ARC2_CHECK_FINAL_H": str(a.hours),
            # Program pass: one attempt a task inside --program-cap tokens (think 18k, then 6k a round, four rounds).
            "ARC2_ATTEMPTS": "1", "ARC2_TOKEN_CAP": str(a.program_cap), "ARC2_ROUNDS": "4",
            "ARC2_THINK_FIRST": str(min(18000, a.program_cap - 6000)), "ARC2_THINK_NEXT": "6000",
            "ARC2_SYNTH_STOP_NEW_MIN": "20",
            # Direct thinking: the long-thinking notebook's settings, up to two samples a task.
            "ARC2_THINK_CAP": str(a.think_cap), "ARC2_MAX_SAMPLES": "2", "ARC2_STOP_NEW_MIN": "12",
            # Score and rewrite the submission every minute, so the live log shows answers as they land.
            "ARC2_TICK_MIN": "1"})
    setup = (SETUP.replace("__PLAN__", a.plan).replace("__ENV__", repr(env))
             .replace("__FILES__", repr(all_files())))
    for src in (setup, RUN):
        compile(src, "cell", "exec")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": CREDITS.splitlines(keepends=True)},
             code_cell(setup), code_cell(RUN)]
    for k, c in enumerate(cells):
        c["id"] = f"cell-{k}"  # nbformat 4.5 wants an id per cell; without one Kaggle logs a warning at start
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    # No docker_image: the run must not depend on any one image (see PURPOSE).
    meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "machine_shape": "NvidiaL4", "dataset_sources": [],
            "competition_sources": ["arc-prize-2026-arc-agi-2"],
            "kernel_sources": [f"{a.owner}/arc2-nvarc-runtime", f"{a.owner}/arc2-py312-runtime",
                               f"{a.owner}/arc2-vllm031-wheelhouse"],
            "model_sources": [NVARC_MODEL, QWEN_MODEL], "keywords": []}
    out = OUT / a.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (out / "build.json").write_text(json.dumps({**vars(a), "env": env}, indent=2))
    print("wrote", DST, "and", out, "plan", a.plan, "owner", a.owner, "rehearsal", a.rehearsal)


if __name__ == "__main__":
    main()
