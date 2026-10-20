"""
Author: Claude Opus 5.5; Qwen-only rehearsal plan and the landing scorer by Claude Fable 5.1 Medium; NVARC-first
    rehearsal scoring by Claude Opus 5.5 Medium
Date: 12-October-2026, rehearsal plan 16-October-2026, NVARC-first rehearsal 16-October-2026
PURPOSE: The ARC-2 hybrid notebook's orchestrator (docs/2026-10-11-arc2-status-and-plan.md sections 8-9).
    Two engines share Kaggle's four L4 cards inside the 12-hour limit:
      NVARC  - the old notebook (Qwen3-4B, test-time LoRA, depth-first decoding), run unchanged by its
               own starter.py over a task list we choose, stopped at its own deadline;
      Qwen   - Qwen3.8-27B served by vLLM 0.31 (MTP 6 with the trimmed draft head, as the long-thinking
               notebook) from our cp312 wheelhouse, installed into its own Python 3.12 (NVARC's image is
               Python 3.11; the server only talks HTTP, so it runs under its own interpreter). The default
               mode ("direct", 13-Oct) thinks and answers with the long-thinking notebook's own cells
               (qwen_direct.py); "synth" drives the program-writing solver (synth/) instead.
    Order is a setting: "nvarc_first" (Qwen then works on NVARC's blank and least-sure tasks first),
    "qwen_first" (verified programs claim their tasks, NVARC skips them and gets more time for the rest), or
    "qwen_only" (16-Oct plan, docs/2026-10-16-arc2-plan-for-son-and-ronens-hours.md): no NVARC at all; one vLLM
    server; a short program-writing pass (synth, one attempt, ARC2_TOKEN_CAP tokens) over every task smallest
    first until stage 1 ends, then direct long thinking on whatever no verified program claimed until stage 2
    ends. With ARC2_REHEARSAL=1 a commit run keeps every public evaluation task and the stage hours the
    notebook sets (instead of the eight-task plumbing check), and a Scorer marks every finished answer against
    the public solutions the minute it lands (timeline.jsonl: one row per answer with its phase, tokens and
    whether it is right, plus a snapshot every five minutes), so the live log shows right answers per hour by
    phase while the run is still going and the summary says which phase earned its clock. The same Scorer runs in an
    "nvarc_first" rehearsal (16-Oct result: NVARC stays first, the program pass is the better Qwen tail), where it
    scores NVARC's answers as they land too and gives Qwen only the tasks a real run would give it.
    Time safety: a valid submission.json exists from the first second and is rewritten atomically after
    every stage; every external process runs in its own process group and is killed at its stage's
    deadline; the final merge has a fixed slot before the hard stop. Merge rule (Kaggle scores a test
    output right if either attempt matches, so order inside a pair does not matter): a verified Qwen
    program plus NVARC's top answer; else NVARC's top answer plus Qwen's best answer that finished thinking
    on its own (a synth partial only fills an empty slot, 16-Oct) when NVARC is unsure (top answer under 30% of its samples, the rule
    fixed in advance on 11-Oct; the plan doc's "under half" in one place is superseded) or has no second
    answer; else NVARC's two. Qwen only works on tasks NVARC left blank or unsure, since only there can its
    answer reach the file: blanks first, then the least sure, smaller first.
    Everything is configurable by environment variables so test_hybrid.py runs it on a laptop with a
    fake NVARC and a fake model server.
SRP/DRY check: Pass - orchestration and the merge; NVARC is its own files, the solver is synth/.
"""
from __future__ import annotations

import bz2
import collections
import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from synth.client import Client  # noqa: E402
from synth.runner import Run, atomic_json, score as synth_score  # noqa: E402
from synth.solver import SolveConfig  # noqa: E402

E = os.environ.get
T0 = float(E("ARC2_START_TS", time.time()))
WORK = Path(E("ARC2_WORK", "/kaggle/working"))
DATA = Path(E("ARC_DATA_DIR", "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"))
NV_OUT = Path(E("ARC2_NVARC_OUT", "/kaggle/inference_outputs"))
PLAN = E("ARC2_PLAN", "nvarc_first")
QWEN_MODE = E("ARC2_QWEN_MODE", "direct")
REHEARSAL = E("ARC2_REHEARSAL") == "1"   # a commit run on the whole public set with real budgets (see PURPOSE)
SHARE_RULE = 0.3
H = 3600.0


def _f(name, default):
    return float(E(name, default))


def tasks_and_mode():
    test = json.loads((DATA / "arc-agi_test_challenges.json").read_text())
    train_ids = set(json.loads((DATA / "arc-agi_training_challenges.json").read_text()))
    hidden = not set(test) <= train_ids
    flag = (E("KAGGLE_IS_COMPETITION_RERUN") or "").strip().lower()
    rerun = hidden or flag in ("1", "true", "yes")
    if rerun:
        return test, None, True
    ev = json.loads((DATA / "arc-agi_evaluation_challenges.json").read_text())
    sol = json.loads((DATA / "arc-agi_evaluation_solutions.json").read_text())
    return ev, sol, False


CH, SOL, RERUN = tasks_and_mode()
# Stage 1 is the first engine of the plan, stage 2 the second; FINAL is when the merge must be written.
if RERUN:
    STAGE1_END = T0 + _f("ARC2_STAGE1_END_H", 8.0 if PLAN == "nvarc_first" else 3.5) * H
    STAGE2_END = T0 + _f("ARC2_STAGE2_END_H", 11.1) * H
    FINAL = T0 + _f("ARC2_FINAL_H", 11.4) * H
else:  # the commit run: a short real check on a few public tasks
    STAGE1_END = T0 + _f("ARC2_CHECK_STAGE1_END_H", 0.3) * H
    STAGE2_END = T0 + _f("ARC2_CHECK_STAGE2_END_H", 0.9) * H
    FINAL = T0 + _f("ARC2_CHECK_FINAL_H", 1.0) * H
    CHECK_TASKS = int(E("ARC2_CHECK_TASKS", "8"))


def log(*a):
    print(f"[hybrid {(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def phase(name, **kw):
    atomic_json({"phase": name, "time": time.time(), "elapsed_min": round((time.time() - T0) / 60, 1), **kw},
                WORK / "phase.json")
    log("phase:", name, kw if kw else "")


# --------------------------------------------------------------------------- processes
def launch(cmd, logfile, env=None, cwd=None):
    fh = open(logfile, "ab")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=cwd or str(WORK),
                            start_new_session=True)


def kill_group(p, name):
    if p is None or p.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=20)
            break
        except subprocess.TimeoutExpired:
            continue
    log(f"{name} stopped (exit {p.poll()})")


def wait_until(p, deadline, name, poll=20):
    """Wait for a process to finish or the deadline; kill its group at the deadline."""
    while p.poll() is None and time.time() < deadline:
        time.sleep(min(poll, max(1, deadline - time.time())))
    if p.poll() is None:
        log(f"{name} reached its deadline")
        kill_group(p, name)
    return p.poll()


class Ticker:
    """Calls fn every period seconds in the background until stopped (used to rewrite the merged
    submission during long stages, so a kill at the hard limit never loses a stage's work)."""

    def __init__(self, fn, period):
        self.fn, self.period, self.stop_evt = fn, period, threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while not self.stop_evt.wait(self.period):
            try:
                self.fn()
            except Exception as e:  # noqa: BLE001
                log(f"periodic write failed: {type(e).__name__}: {e}")

    def stop(self):
        self.stop_evt.set()


# --------------------------------------------------------------------------- NVARC
def run_nvarc(task_ids, end_time, on_tick=None):
    if not task_ids or end_time - time.time() < _f("ARC2_MIN_NVARC_S", 600):
        log("NVARC skipped (no tasks or too little time left)")
        return
    tf = WORK / "nvarc_tasks.json"
    atomic_json(task_ids, tf)
    env = os.environ.copy()
    # NVARC runs on the interpreter that runs this driver: in the notebook, its own bundled Python 3.11 with its
    # packages inside (build_nvarc_runtime.py), plus the ptxas that came with them.
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    ptxas = E("ARC2_NVARC_PTXAS") or "/usr/local/cuda/bin/ptxas"
    env.update(ARC_TASKS_FILE=str(tf), UNSLOTH_DISABLE_STATISTICS="1", OMP_NUM_THREADS="12",
               TRITON_PTXAS_PATH=ptxas)
    cmd = (E("ARC2_NVARC_CMD") or f"{sys.executable} starter.py --end-time {{end}}").format(end=end_time)
    phase("nvarc", tasks=len(task_ids), until_min=round((end_time - T0) / 60))
    p = launch(cmd.split(), WORK / "nvarc.log", env=env)
    ticker = Ticker(on_tick, _f("ARC2_TICK_MIN", 15) * 60) if on_tick else None
    # The starter's workers stop taking tasks at end_time; give them two minutes to save, then kill.
    wait_until(p, end_time + _f("ARC2_NVARC_GRACE_S", 120), "NVARC")
    if ticker:
        ticker.stop()
    if E("ARC2_SKIP_GPU_WAIT") != "1":
        gpu_free(timeout=120)


def gpu_free(timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            used = [int(x) for x in out.split()]
            if used and max(used) < 1500:
                return True
        except Exception:
            return True
        time.sleep(5)
    log("warning: GPU memory not fully released")
    return False


def rank_probmul3(guesses, baseline=3.0):
    """NVARC's selection rule (arc_decoder score_full_probmul_3): group identical grids, score each by its
    beam scores plus mean augmentation scores. Returns [(score, count, grid)] best first."""
    import numpy as np
    groups = {}
    for g in guesses:
        sol = np.asarray(g["solution"])
        if sol.ndim != 2 or not all(0 < x <= 30 for x in sol.shape):
            continue
        h = (sol.shape, sol.tobytes())
        x = groups.setdefault(h, [[], sol])
        x[0].append(g)
    scored = []
    for gs, sol in groups.values():
        inf = float(np.sum([baseline - g["beam_score"] for g in gs]))
        aug = float(np.mean([np.sum([baseline - s for s in g["score_aug"]]) for g in gs]))
        scored.append((inf + aug, len(gs), sol.tolist()))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def read_nvarc():
    """{(task, test index): {"ranked": [grid, ...], "share": top answer's share of samples}}."""
    raw = collections.defaultdict(list)
    if NV_OUT.is_dir():
        for f in NV_OUT.iterdir():
            try:
                with bz2.BZ2File(f) as fh:
                    raw[f.name.split(".")[0]].extend(pickle.load(fh))
            except Exception as e:  # noqa: BLE001 - a file being written at the kill is skipped
                log(f"NVARC output {f.name} unreadable: {type(e).__name__}")
    res = {}
    for bk, guesses in raw.items():
        t, _, i = bk.rpartition("_")
        r = rank_probmul3(guesses)
        if r:
            tot = sum(c for _, c, _ in r)
            res[(t, int(i))] = {"ranked": [g for _, _, g in r[:3]], "share": r[0][1] / tot}
    return res


# --------------------------------------------------------------------------- Qwen
PY312_DIR = Path(E("ARC2_PY312_DIR", "/tmp/py312"))
PY312 = PY312_DIR / "python" / "bin" / "python3"
SHIM = Path(E("ARC2_QWEN_SHIM", "/tmp/qwen-shim"))
REAL_DRIVER = "/usr/local/nvidia/lib64"


def install_vllm():
    """Unpack the relocatable Python 3.12 (build_py312_runtime.py's output) and install the vLLM 0.31 wheelhouse
    into it, offline. Runs on the CPU while NVARC uses the cards; the notebook's own packages are never touched."""
    if E("ARC2_VLLM_CMD"):
        return None  # tests supply their own server
    tgz, wheels = E("ARC2_PY312_TGZ"), E("ARC2_WHEEL_DIR")
    cmd = (f"rm -rf {PY312_DIR} && mkdir -p {PY312_DIR} && tar -xzf {tgz} -C {PY312_DIR} && "
           f"env -u PYTHONPATH -u PYTHONHOME {PY312} -m pip install -q --no-input --no-index --find-links {wheels} "
           f"vllm==0.31.0 && env -u PYTHONPATH -u PYTHONHOME {PY312} -c "
           f"'import torch, vllm; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__)'")
    log("installing vLLM into its own Python 3.12 (CPU, alongside NVARC)")
    return launch(["bash", "-c", cmd], WORK / "vllm_install.log")


def _write_shim():
    """sitecustomize for the server's interpreter (every vLLM worker runs it at start): applies the draft-head vocab
    trim when its id list is present. Kept out of the Python 3.12 tree so that tree stays a plain install."""
    SHIM.mkdir(parents=True, exist_ok=True)
    trim = WORK / "draft_vocab_trim.py"
    if trim.exists():
        (SHIM / "draft_vocab_trim.py").write_text(trim.read_text())
    (SHIM / "sitecustomize.py").write_text(
        "import os, sys\n"
        "if os.environ.get('ARC2_DRAFT_VOCAB'):\n"
        "    try:\n"
        "        import draft_vocab_trim; draft_vocab_trim.install()\n"
        "    except Exception as e:\n"
        "        print('[draft_vocab_trim] not applied:', repr(e)[:300], file=sys.stderr, flush=True)\n")


def server_cmd_env():
    lanes = E("ARC2_LANES", "16")
    spec = {"method": "mtp", "num_speculative_tokens": int(E("ARC2_MTP", "6")), "attention_backend": "TRITON_ATTN",
            "use_local_argmax_reduction": True}
    # The long-thinking notebook's 0.31 server (lt-v031-mtp6-la-trim16k-16, 13-Oct): fp8 KV on Triton (FlashInfer's
    # fp8 attention needs SM90), 0.90 / 4096 leave room for buffers the memory profile misses, no prefix caching,
    # raw /v1/completions only (no chat parsers).
    cmd = [str(PY312), "-m", "vllm.entrypoints.openai.api_server", "--model", E("ARC2_QWEN_MODEL_DIR", ""),
           "--served-model-name", "qwen3.8-27b", "--host", "127.0.0.1", "--port", "8000",
           "--tensor-parallel-size", "4", "--gpu-memory-utilization", E("ARC2_GPU_UTIL", "0.90"),
           "--max-num-batched-tokens", "4096", "--no-enable-prefix-caching", "--max-model-len", E("ARC2_MAX_LEN", "131072"),
           "--limit-mm-per-prompt", '{"image":0,"video":0}', "--max-num-seqs", lanes, "--trust-remote-code",
           "--kv-cache-dtype", "fp8", "--attention-backend", "TRITON_ATTN", "--no-async-scheduling",
           "--speculative-config", json.dumps(spec, separators=(",", ":"))]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "TRITON_PTXAS_PATH")}
    _write_shim()
    env.update(PYTHONPATH=str(SHIM), PYTHONNOUSERSITE="1", VLLM_FORCE_ATTN_BACKEND="TRITON_ATTN",
               VLLM_USE_FLASHINFER_SAMPLER="0", PYTORCH_ALLOC_CONF="expandable_segments:True",
               VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1", CUDA_VISIBLE_DEVICES=E("ARC2_QWEN_GPUS", "0,1,2,3"))
    vocab = WORK / "draft_vocab.json"
    if vocab.exists() and E("ARC2_DRAFT_TRIM", "1") == "1":
        env["ARC2_DRAFT_VOCAB"] = str(vocab)
    if os.path.exists(REAL_DRIVER + "/libcuda.so"):
        # torch 2.13 is a CUDA 13 build: the host's real driver, never the image's older compat copy or its CUDA 12
        # libraries (torch brings its own).
        env.update(LD_LIBRARY_PATH=REAL_DRIVER, LIBRARY_PATH=REAL_DRIVER, LD_PRELOAD=REAL_DRIVER + "/libcuda.so",
                   TRITON_LIBCUDA_PATH=REAL_DRIVER)
    return cmd, env


def start_vllm(installer):
    if installer is not None:
        if wait_until(installer, time.time() + 2400, "vLLM install") != 0:
            log("vLLM install failed; Qwen phase skipped")
            return None
    if E("ARC2_VLLM_CMD"):
        cmd, env = E("ARC2_VLLM_CMD").split(), os.environ.copy()
    else:
        cmd, env = server_cmd_env()
    phase("vllm_start")
    p = launch(cmd, WORK / "vllm_server.log", env=env)
    client = Client(E("ARC2_QWEN_BASE", "http://127.0.0.1:8000"), "qwen3.8-27b",
                    request_timeout=_f("ARC2_REQ_TIMEOUT", 3600), retries=2)
    ready_by = time.time() + _f("ARC2_READY_MIN", 30) * 60
    while time.time() < ready_by:
        if p.poll() is not None:
            log(f"vLLM exited during start (code {p.returncode})")
            return None
        if client.healthy():
            log("vLLM ready")
            return p, client
        time.sleep(10)
    log("vLLM not ready in time; Qwen phase skipped")
    kill_group(p, "vLLM")
    return None


def synth_config():
    return SolveConfig(effort=E("ARC2_EFFORT", "xhigh"), max_rounds=int(E("ARC2_ROUNDS", "6")),
                       token_cap=int(E("ARC2_TOKEN_CAP", "60000")), think_first=int(E("ARC2_THINK_FIRST", "28000")),
                       think_next=int(E("ARC2_THINK_NEXT", "10000")), answer_cap=int(E("ARC2_ANSWER_CAP", "3000")))


def run_qwen(task_ids, end_time, installer, on_tick=None):
    if not task_ids or end_time - time.time() < _f("ARC2_MIN_QWEN_S", 1200):
        log("Qwen skipped (no tasks or too little time left)")
        if installer is not None:
            kill_group(installer, "vLLM install")
        return {}
    started = start_vllm(installer)
    if not started:
        return {}
    server, client = started
    phase("qwen", mode=QWEN_MODE, tasks=len(task_ids), until_min=round((end_time - T0) / 60))
    if QWEN_MODE == "direct":
        res = run_direct(task_ids, end_time, on_tick)
        kill_group(server, "vLLM")
        return res
    run = Run(CH, task_ids, client, synth_config(), str(WORK / "synth"), lanes=int(E("ARC2_LANES", "12")),
              attempts=int(E("ARC2_ATTEMPTS", "2")), deadline=end_time,
              stop_new_at=end_time - _f("ARC2_STOP_NEW_MIN", 12) * 60, sandbox_python=sys.executable, log=log)
    done = lambda: {t: st for t, st in run.state.items() if st.get("attempts")}  # noqa: E731
    ticker = Ticker(lambda: on_tick(done()), _f("ARC2_TICK_MIN", 15) * 60) if on_tick else None
    th = threading.Thread(target=run.go, daemon=True)
    th.start()
    th.join(timeout=max(1, end_time - time.time() + 30))
    if ticker:
        ticker.stop()
    kill_group(server, "vLLM")
    return done()


QWEN_WORK = WORK / "qwen"


def read_direct():
    try:
        return json.loads((QWEN_WORK / "qwen_answers.json").read_text())
    except Exception:  # noqa: BLE001 - not written yet, or caught mid-replace
        return {}


def run_direct(task_ids, end_time, on_tick=None):
    """qwen_direct.py as a child in its own process group, stopped at end_time; returns its ranked answers."""
    QWEN_WORK.mkdir(parents=True, exist_ok=True)
    tf = QWEN_WORK / "tasks.json"
    atomic_json({t: CH[t] for t in task_ids}, tf)
    env = os.environ.copy()
    env.update(ARC2_QWEN_TASKS=str(tf), ARC2_QWEN_WORK=str(QWEN_WORK), ARC2_QWEN_END_TS=str(end_time),
               ARC2_QWEN_CELLS=str(WORK / "qwen_cells"), ARC2_START_TS=str(T0))
    if not RERUN and not REHEARSAL:  # the commit run checks the plumbing on small tasks with a short think
        env.setdefault("ARC2_THINK_CAP", E("ARC2_CHECK_THINK_CAP", "4000"))
        env.setdefault("ARC2_MIN_THINK", "1000")
        env.setdefault("ARC2_STOP_NEW_MIN", "3")
    p = launch([sys.executable, "-u", str(WORK / "qwen_direct.py")], WORK / "qwen_direct.log", env=env)
    ticker = Ticker(lambda: on_tick(read_direct()), _f("ARC2_TICK_MIN", 15) * 60) if on_tick else None
    wait_until(p, end_time + 30, "Qwen client")
    if ticker:
        ticker.stop()
    return read_direct()


# --------------------------------------------------------------------------- Qwen only (16-Oct rehearsals)
def combine(synth: dict, direct: dict) -> dict:
    """One Qwen result per task for merge(): a task with a verified program keeps the program pass's record
    (its grid goes to attempt 1); otherwise the direct answers lead (natural-first ranked) and the program pass's
    partial grids fill any spare slot. Tokens are both phases' together."""
    out = {}
    for t in set(synth) | set(direct):
        s, d = synth.get(t, {}), direct.get(t, {})
        if s.get("verified") or not d:
            out[t] = s if s else d
            continue
        n = len(CH[t]["test"])
        answers, labels = [], []
        for i in range(n):
            grids, labs = [], []
            for src in (d, s):
                a, lab = src.get("answers") or [], src.get("labels") or []
                for g, l in zip(a[i] if i < len(a) else [], lab[i] if i < len(lab) else []):
                    if g not in grids:
                        grids.append(g)
                        labs.append(l)
            answers.append(grids[:2])
            labels.append(labs[:2])
        out[t] = {"answers": answers, "labels": labels, "verified": False, "samples": d.get("samples", 0),
                  "tokens": s.get("tokens", 0) + d.get("tokens", 0)}
    return out


def direct_tokens() -> dict:
    """Tokens each task has cost the direct phase so far, from the vote cell's per-sample records
    (qwen/votes/<task>.jsonl, one line per finished sample with its token count)."""
    out = {}
    vd = QWEN_WORK / "votes"
    if vd.is_dir():
        for f in vd.glob("*.jsonl"):
            try:
                out[f.stem] = sum(int(json.loads(line).get("tokens") or 0) for line in f.read_text().splitlines()
                                  if line.strip())
            except Exception:  # noqa: BLE001 - a line being written is skipped this tick
                pass
    return out


class Scorer:
    """Marks every finished answer against the public solutions the minute it lands (rehearsal runs, SOL known).
    timeline.jsonl gets one row per task whose answer set changed ({engine, task, points, label, tokens, phase,
    t_min}) and a snapshot row every five minutes; summary() turns that into right answers per hour by phase,
    tokens per right answer and the verified-program precision, which is what the 16-Oct plan reads."""

    def __init__(self):
        self.path = WORK / "timeline.jsonl"
        self.seen = {}
        self.phases = {}
        self.current = None
        self.last_snap = 0.0
        self.lock = threading.Lock()

    def begin(self, name):
        self.current = name
        self.phases[name] = {"start": time.time(), "end": None}

    def end(self, name):
        if name in self.phases:
            self.phases[name]["end"] = time.time()
        self.current = None

    @staticmethod
    def points(answers, t):
        sols = SOL[t]
        return sum(1 for i, truth in enumerate(sols) if i < len(answers) and truth in answers[i][:2]) / len(sols)

    def _row(self, row):
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    @staticmethod
    def nvarc_states(nvarc):
        """read_nvarc()'s {(task, output): {"ranked": [...]}} as per-task answer states: NVARC's top two per output,
        which is what merge() would put in the file for a task Qwen does not touch."""
        out = {}
        for (t, i), o in nvarc.items():
            if t in CH:
                st = out.setdefault(t, {"answers": [[] for _ in CH[t]["test"]], "labels": [[] for _ in CH[t]["test"]]})
                if i < len(st["answers"]):
                    st["answers"][i] = o["ranked"][:2]
                    st["labels"][i] = ["nvarc"] * len(st["answers"][i])
        return out

    def tick(self, synth=None, direct=None, snapshot=False, nvarc=None):
        """Score what has landed; `snapshot` forces a snapshot row (used at each phase's end). `nvarc` is read_nvarc()'s
        output in an NVARC-first rehearsal."""
        if SOL is None:
            return
        with self.lock:
            now = time.time()
            t_min = round((now - T0) / 60, 1)
            dtok = direct_tokens() if direct else {}
            self.nvarc = nvarc if nvarc is not None else getattr(self, "nvarc", None)
            nvs = self.nvarc_states(self.nvarc) if self.nvarc else {}
            for engine, states in (("program", synth or {}), ("direct", direct or {}), ("nvarc", nvs)):
                for t, st in states.items():
                    if t not in SOL:
                        continue
                    pts = self.points(st.get("answers") or [], t)
                    n = (len(st.get("attempts") or []) if engine == "program" else
                         sum(len(a) for a in st["answers"]) if engine == "nvarc" else st.get("samples", 0))
                    tokens = st.get("tokens", 0) if engine == "program" else dtok.get(t, 0) if engine == "direct" else 0
                    labels = st.get("labels") or [[]]
                    label = "verified" if st.get("verified") else (labels[0][0] if labels and labels[0] else "none")
                    key = (engine, t)
                    prev = self.seen.get(key)
                    if prev and prev["points"] == pts and prev["n"] == n:
                        continue
                    self.seen[key] = {"points": pts, "n": n, "tokens": tokens, "t_min": t_min, "phase": self.current,
                                      "label": label, "first_right_min": (prev or {}).get("first_right_min")}
                    if pts > 0 and self.seen[key]["first_right_min"] is None:
                        self.seen[key]["first_right_min"] = t_min
                        self.seen[key]["first_right_tokens"] = tokens
                    self._row({"t_min": t_min, "phase": self.current, "engine": engine, "task": t, "points": pts,
                               "label": label, "n": n, "tokens": tokens})
            if snapshot or now - self.last_snap >= 300 or self.last_snap == 0:
                self.last_snap = now
                snap = self.snapshot(synth or {}, direct or {}, t_min)
                self._row(snap)
                log("score:", json.dumps(snap, separators=(",", ":")))

    def union_points(self, synth, direct):
        # What the submission file would score now: merge() of NVARC (if any) with the Qwen phases' answers.
        q = combine(synth, direct)
        if self.nvarc:
            return round(kaggle_points(merge(self.nvarc, q)[0], SOL, list(CH)), 2)
        return round(sum(self.points(s.get("answers") or [], t) for t, s in q.items() if t in SOL), 2)

    def snapshot(self, synth, direct, t_min):
        nvs = self.nvarc_states(self.nvarc) if getattr(self, "nvarc", None) else {}
        return {"snapshot": True, "t_min": t_min, "phase": self.current,
                "nvarc_points": round(sum(self.points(s["answers"], t) for t, s in nvs.items() if t in SOL), 2),
                "nvarc_done": len(nvs),
                "program_points": round(sum(self.points(s.get("answers") or [], t) for t, s in synth.items()
                                            if t in SOL), 2),
                "direct_points": round(sum(self.points(s.get("answers") or [], t) for t, s in direct.items()
                                           if t in SOL), 2),
                "union_points": self.union_points(synth, direct),
                "program_done": len(synth), "program_verified": sum(1 for s in synth.values() if s.get("verified")),
                "direct_done": len(direct), "program_tokens": sum(s.get("tokens", 0) for s in synth.values()),
                "direct_tokens": sum(direct_tokens().values()) if direct else 0}

    def summary(self, synth, direct):
        out = {"phases": {}}
        for name, ph in self.phases.items():
            end = ph["end"] or time.time()
            hours = max(1e-6, (end - ph["start"]) / 3600)
            engine = name if name in ("program", "nvarc") else "direct"
            rows = [v for (e, t), v in self.seen.items() if e == engine]
            right = sum(v["points"] for v in rows)
            tokens = sum(v["tokens"] for v in rows)
            out["phases"][name] = {"hours": round(hours, 2), "tasks_done": len(rows), "right": round(right, 2),
                                   "right_per_hour": round(right / hours, 2), "tokens": tokens,
                                   "tokens_per_right": int(tokens / right) if right else None,
                                   "right_tasks_median_tokens": sorted(v.get("first_right_tokens", 0) for v in rows
                                                                       if v["points"] > 0)[len([v for v in rows if v["points"] > 0]) // 2]
                                   if any(v["points"] > 0 for v in rows) else None}
        if synth:
            out["program_score"] = synth_score(synth, SOL)
        out["union_points"] = self.union_points(synth, direct)
        out["tasks"] = len(CH)
        return out


def run_qwen_only(task_ids):
    """The qwen_only plan: one server for both phases. Returns (combined results, rehearsal summary or None)."""
    installer = install_vllm()
    started = start_vllm(installer)
    if not started:
        return {}, None
    server, client = started
    try:
        chk = subprocess.run([sys.executable, "-c", "import numpy, scipy; print('sandbox ok', numpy.__version__,"
                              " scipy.__version__)"], capture_output=True, text=True, timeout=120)
        log("sandbox python:", sys.executable, (chk.stdout or chk.stderr).strip()[:200])
    except Exception as e:  # noqa: BLE001
        log("sandbox python check failed:", repr(e)[:200])
    scorer = Scorer()
    lanes = int(E("ARC2_LANES", "16"))
    synth, direct = {}, {}
    # Phase 1: the program pass. One attempt a task, smallest first, every task before the stage ends.
    phase("program_pass", tasks=len(task_ids), until_min=round((STAGE1_END - T0) / 60))
    scorer.begin("program")
    run = Run(CH, task_ids, client, synth_config(), str(WORK / "synth"), lanes=lanes,
              attempts=int(E("ARC2_ATTEMPTS", "1")), deadline=STAGE1_END,
              stop_new_at=STAGE1_END - _f("ARC2_SYNTH_STOP_NEW_MIN", 20) * 60, sandbox_python=sys.executable, log=log)
    done = lambda: {t: st for t, st in run.state.items() if st.get("attempts")}  # noqa: E731

    def tick_synth():
        s = done()
        scorer.tick(synth=s)
        write(merge({}, combine(s, {}))[0], "program pass so far")

    ticker = Ticker(tick_synth, _f("ARC2_TICK_MIN", 15) * 60)
    th = threading.Thread(target=run.go, daemon=True)
    th.start()
    th.join(timeout=max(1, STAGE1_END - time.time() + 30))
    ticker.stop()
    synth = done()
    scorer.tick(synth=synth, snapshot=True)
    scorer.end("program")
    write(merge({}, combine(synth, {}))[0], "after program pass")
    verified = {t for t, st in synth.items() if st.get("verified")}
    log(f"program pass: {len(synth)} tasks tried, {len(verified)} verified, "
        f"{sum(s.get('tokens', 0) for s in synth.values())} tokens")
    # Phase 2: direct long thinking on everything a verified program did not claim, smallest first.
    rest = [t for t in task_ids if t not in verified]
    if rest and STAGE2_END - time.time() >= _f("ARC2_MIN_QWEN_S", 1200):
        scorer.begin("direct")

        def tick_direct(q):
            scorer.tick(synth=synth, direct=q)
            write(merge({}, combine(synth, q))[0], "direct so far")

        direct = run_direct(rest, STAGE2_END, on_tick=tick_direct)
        scorer.tick(synth=synth, direct=direct, snapshot=True)
        scorer.end("direct")
    else:
        log("direct phase skipped (nothing left or too little time)")
    kill_group(server, "vLLM")
    combined = combine(synth, direct)
    return combined, (scorer.summary(synth, direct) if SOL is not None else None)


# --------------------------------------------------------------------------- merge
def _valid(g):
    return (isinstance(g, list) and 1 <= len(g) <= 30 and all(isinstance(r, list) and 1 <= len(r) <= 30 for r in g)
            and len({len(r) for r in g}) == 1 and all(type(c) is int and 0 <= c <= 9 for r in g for c in r))


def merge(nvarc: dict, qwen: dict, share_rule: float = SHARE_RULE) -> tuple[dict, dict]:
    sub, why = {}, collections.Counter()
    for t, task in CH.items():
        q = qwen.get(t, {})
        rows = []
        for i, test in enumerate(task["test"]):
            nv = nvarc.get((t, i), {})
            nvr = [g for g in nv.get("ranked", []) if _valid(g)]
            ans = (q.get("answers") or [])
            labels = (q.get("labels") or [])
            qa = [g for g in (ans[i] if i < len(ans) else []) if _valid(g)]
            ql = labels[i] if i < len(labels) else []
            qv = [g for g, lab in zip(qa, ql) if lab == "verified"]
            # May displace NVARC's second answer: a direct answer that finished thinking on its own. A synth
            # program's best partial (it failed some example) and a forced (cut-off) answer only fill an empty slot:
            # in the 16-Oct split replay, partials displacing an unsure NVARC's second answer lost 2 of 2.5 points
            # and won none (arc2/replay/split_replay.py; IMPROVEMENT_LOG 16-Oct 17:30 UTC).
            qn = [g for g, lab in zip(qa, ql) if lab == "natural"]
            qo = [g for g in qa if g not in qv]
            picks = []
            if qv:
                picks.append(qv[0]); why["qwen_verified"] += 1
                picks += [g for g in nvr + qv[1:] + qo if g not in picks][:1]
            elif nvr:
                picks.append(nvr[0]); why["nvarc_top"] += 1
                unsure = nv.get("share", 0.0) < share_rule or len(nvr) < 2
                second = [g for g in qn if g != nvr[0]][:1] if unsure else []
                if second:
                    why["qwen_second"] += 1
                else:
                    second = nvr[1:2] or [g for g in qo if g != nvr[0]][:1]
                picks += second
            elif qo:
                picks.append(qo[0]); why["qwen_only"] += 1
            for g in qo + [test["input"]]:
                if len(picks) >= 2:
                    break
                if g not in picks and _valid(g):
                    picks.append(g)
            if not picks:
                picks = [test["input"]]; why["fallback"] += 1
            if len(picks) == 1:
                picks.append(picks[0])
            rows.append({"attempt_1": picks[0], "attempt_2": picks[1]})
        sub[t] = rows
    return sub, dict(why)


def validate(sub):
    if set(sub) != set(CH):
        raise ValueError("task ids differ from the challenges")
    for t, task in CH.items():
        if len(sub[t]) != len(task["test"]):
            raise ValueError(f"{t}: wrong number of test outputs")
        for row in sub[t]:
            if set(row) != {"attempt_1", "attempt_2"} or not all(_valid(g) for g in row.values()):
                raise ValueError(f"{t}: bad answer row")


def write(sub, label):
    validate(sub)
    # A commit run answers a few public tasks, not the test file, so it writes beside the notebook's fallback
    # submission.json instead of over it; the notebook's last cell checks it.
    atomic_json(sub, WORK / ("submission.json" if RERUN else "check_submission.json"))
    log(f"submission written ({label})")


def kaggle_points(sub, sol, ids):
    pts = 0.0
    for t in ids:
        n = len(sol[t])
        pts += sum(1 for i, truth in enumerate(sol[t]) if truth in (sub[t][i]["attempt_1"], sub[t][i]["attempt_2"])) / n
    return pts


# --------------------------------------------------------------------------- main
def task_cells(task):
    grids = [g for ex in task["train"] for g in ex.values()] + [ex["input"] for ex in task["test"]]
    return sum(len(g) * len(g[0]) for g in grids if len(g))


def main():
    global CH
    WORK.mkdir(parents=True, exist_ok=True)
    if not RERUN and not REHEARSAL:
        # Commit run: the same pipeline on the smallest public tasks, with short budgets.
        keep = sorted(CH, key=lambda k: (task_cells(CH[k]), k))[:CHECK_TASKS]
        CH = {k: CH[k] for k in keep}
    write(merge({}, {})[0], "fallback: test inputs")
    by_size = sorted(CH, key=lambda k: (task_cells(CH[k]), k))
    nvarc, qwen, rehearsal = {}, {}, None
    if PLAN == "qwen_only":
        qwen, rehearsal = run_qwen_only(by_size)   # starts its own installer and server
    elif PLAN == "qwen_first":
        installer = install_vllm()
        qwen = run_qwen(by_size, STAGE1_END, installer, on_tick=lambda q: write(merge({}, q)[0], "Qwen so far"))
        write(merge({}, qwen)[0], "after Qwen")
        verified = {t for t, st in qwen.items() if st.get("verified")}
        run_nvarc([t for t in by_size if t not in verified], STAGE2_END,
                  on_tick=lambda: write(merge(read_nvarc(), qwen)[0], "NVARC so far"))
        nvarc = read_nvarc()
    else:
        installer = install_vllm()
        # A rehearsal (commit run on the public set, ARC2_REHEARSAL=1) scores NVARC and then Qwen as they land.
        scorer = Scorer() if REHEARSAL and SOL is not None else None

        def nv_tick():
            nv = read_nvarc()
            write(merge(nv, {})[0], "NVARC so far")
            if scorer:
                scorer.tick(nvarc=nv)
        if scorer:
            scorer.begin("nvarc")
        run_nvarc(by_size, STAGE1_END, on_tick=nv_tick)
        nvarc = read_nvarc()
        write(merge(nvarc, {})[0], "after NVARC")
        if scorer:
            scorer.tick(nvarc=nvarc, snapshot=True)
            scorer.end("nvarc")

        def weak(t):
            outs = [nvarc.get((t, i)) for i in range(len(CH[t]["test"]))]
            blank = any(o is None or len(o["ranked"]) < 2 for o in outs)
            share = min((o["share"] for o in outs if o), default=0.0)
            return (not blank, share >= SHARE_RULE, share, task_cells(CH[t]))
        order = sorted(CH, key=weak)
        if (RERUN or REHEARSAL) and E("ARC2_QWEN_ALL") != "1":
            # Only a blank or unsure output lets Qwen's answer into the file (merge), so the rest are not worth a token.
            # A rehearsal filters the same way, so it measures what a submission would do.
            order = [t for t in order if weak(t)[0] is False or weak(t)[1] is False]
        tail = "program" if QWEN_MODE == "synth" else "direct"
        if tail == "program":
            # A program attempt costs about the same tokens anywhere (the 30k cap) but verifies far more often on small
            # tasks, so the program tail takes NVARC's weak tasks smallest first: +2.7 points against +1.5 for the
            # blank-first order with two hours left in the 16-Oct split replay (one draw; a task or two apart).
            order = sorted(order, key=lambda k: (task_cells(CH[k]), k))
        log(f"Qwen tasks: {len(order)} of {len(CH)} "
            f"({'smallest first' if tail == 'program' else 'NVARC blank or unsure first'})")

        def q_tick(q):
            write(merge(nvarc, q)[0], "Qwen so far")
            if scorer:
                scorer.tick(**{"synth" if tail == "program" else "direct": q}, nvarc=nvarc)
        if scorer:
            # The tail's clock includes the vLLM start (its install ran on the CPU during NVARC): the real cost.
            scorer.begin(tail)
        qwen = run_qwen(order, STAGE2_END, installer, on_tick=q_tick)
        if scorer:
            scorer.tick(**{"synth" if tail == "program" else "direct": qwen}, nvarc=nvarc, snapshot=True)
            scorer.end(tail)
            rehearsal = scorer.summary(qwen if tail == "program" else {}, qwen if tail == "direct" else {})
    phase("merge")
    sub, why = merge(nvarc, qwen)
    write(sub, f"final {why}")
    summary = {"plan": PLAN, "qwen_mode": QWEN_MODE, "rerun": RERUN, "rehearsal": REHEARSAL, "tasks": len(CH),
               "nvarc_outputs": len(nvarc),
               "qwen_tasks": len(qwen), "qwen_verified": sum(1 for s in qwen.values() if s.get("verified")),
               "qwen_tokens": sum(s.get("tokens", 0) for s in qwen.values()), "merge": why,
               "elapsed_min": round((time.time() - T0) / 60, 1)}
    if SOL is not None:
        ids = list(CH)
        summary["points_final"] = kaggle_points(sub, SOL, ids)
        summary["points_nvarc_only"] = kaggle_points(merge(nvarc, {})[0], SOL, ids)
        summary["points_qwen_only"] = kaggle_points(merge({}, qwen)[0], SOL, ids)
        if qwen and QWEN_MODE == "synth":
            summary["qwen_score"] = synth_score(qwen, SOL)
        if rehearsal is not None:
            summary["rehearsal"] = rehearsal
    atomic_json(summary, WORK / "hybrid_summary.json")
    phase("complete", **{k: v for k, v in summary.items() if k in ("elapsed_min", "qwen_verified")})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
