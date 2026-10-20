"""
Author: Claude Opus 5.5
Date: 06-October-2026
PURPOSE: Builds arc2-qwen38-xhigh.ipynb from Delong Yang's public notebook "arc-agi-2 inference
    qwen3.8-27b-fp8 within 4 hours" (kaggle.com/code/delongyang/..., saved untouched beside this file
    as public_delongyang_q38.ipynb): Qwen3.8-27B (official FP8, Kaggle model mikedan7/qwen3-8-27b-fp8-
    official) served by vLLM across Kaggle's four L4 cards, solving every task by reasoning, with a process
    deadline and an early atomic fallback. Infrastructure failures outside the process remain possible. Every change below is a checked text
    replacement:
      1. Thinking at the model's own default and top level, xhigh, instead of the public notebook's
         forced "medium". ARC Prize's semi-private ARC-AGI-2 board: Qwen3.8-27B xhigh 42.4 %, medium
         13.2 %, low 22.8 % (arcprize.org/media/data/leaderboard/v2.json, read 6-Oct-2026).
      2. Input paths found by search: notebooks pushed from the API mount the competition, the model
         and the wheelhouse at different paths than the editor does (our NVARC notebook's version 2
         died on that).
      3. The competition rerun solves the hidden test in "submit" mode with the deadline counted from
         the notebook's FIRST cell (680 minutes, leaving room under Kaggle's 12 hours).
      4. (replaced by change 8 after the 6-Oct audit: an install-only commit run let two fatal faults
         through, so the commit run now does a short real check.)
      5. (6-Oct audit) Answers written in Kaggle's own shape (one list item per test grid, each with
         attempt_1 and attempt_2; checked against sample_submission.json and our scored NVARC file).
         The public notebook wrote a dict per task, which Kaggle would not have scored.
      6. Sampling from the model card's thinking-mode settings (temperature 1.0, top_p 0.95, top_k 20)
         instead of greedy; an explicit 65536-token completion budget at xhigh and four concurrent requests.
      7. Request recovery and an external process deadline; puzzles still without an answer get retry passes while time is left.
      8. The commit run is a short real check (about 15 minutes of the four cards): server start,
         a held-out transformation and four public puzzles using production xhigh settings, then
         the full placeholder test through the writer. Zero parsed public answers fails the check.
         This verifies operation, not competition performance or the full hidden workload.
      9. Scoring run detected by Kaggle's rerun variable OR by the test file not being the
         placeholder (all placeholder tasks are training tasks).
    Run: python3 build_q38.py   (writes arc2-qwen38-xhigh.ipynb)
SRP/DRY check: Pass - one builder; the pipeline itself is the public notebook's.
"""
import json
import pathlib

HERE = pathlib.Path(__file__).parent
SRC = HERE / "public_delongyang_q38.ipynb"
DST = HERE / "arc2-qwen38-xhigh.ipynb"


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} match(es), found {n}: {old[:90]!r}"
    return text.replace(old, new)


nb = json.loads(SRC.read_text())
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"])  # noqa: E731

PRELUDE = '''# --- Added by the Boss's ARC-2 session (6-Oct-2026): clock, mode and input paths. ---
import glob, os, time, json
RUN_START_TS = float(os.environ.get("ARC2_START_TS", time.time()))                     # the deadline counts from the notebook's first cell
RERUN_FLAG = os.getenv("KAGGLE_IS_COMPETITION_RERUN")


def _find(marker, must_contain=""):
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
            if must_contain in p.lower()]
    return sorted(hits, key=len)[0] if hits else None


ARC_DATA = _find("arc-agi_test_challenges.json") or "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
MODEL_DIR = _find("config.json", "qwen3-8-27b-fp8") or "/kaggle/input/models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1"
WHEEL_DIR = _find("requirements.lock", "wheelhouse") or "/kaggle/input/datasets/mirzamilanfarabi/arc3-vllm-h100-wheelhouse-v3"
try:   # the placeholder test file holds only training tasks; the hidden one does not
    HIDDEN_SET = not set(json.load(open(f"{ARC_DATA}/arc-agi_test_challenges.json"))) <= \
        set(json.load(open(f"{ARC_DATA}/arc-agi_training_challenges.json")))
except Exception:
    HIDDEN_SET = False
RERUN = competition_rerun(RERUN_FLAG, ["hidden"] if HIDDEN_SET else [], [])
DEADLINE_MIN = 680 if RERUN else 45
print("rerun:", RERUN, "| hidden set:", HIDDEN_SET, "| data:", ARC_DATA, "| model:", MODEL_DIR, "| wheels:", WHEEL_DIR)
RUN_MODE = "submit"
CHALLENGES_PATH = f"{ARC_DATA}/arc-agi_test_challenges.json"
SOLUTIONS_PATH = f"{ARC_DATA}/arc-agi_evaluation_solutions.json"
'''

# 1. thinking level
c4 = src(4)
c4 = sub(c4, "'{\"reasoning_effort\": \"medium\"}'", "'{\"reasoning_effort\": \"xhigh\"}'")
# 2. paths
c4 = sub(c4, 'model_path = "/kaggle/input/models/mikedan7/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1"',
         "model_path = MODEL_DIR")
c2 = src(2)
c2 = sub(c2, 'wheel_dir = "/kaggle/input/datasets/mirzamilanfarabi/arc3-vllm-h100-wheelhouse-v3"',
         "wheel_dir = WHEEL_DIR")
# The parent writes a fallback before this installation worker starts.
c2 = sub(c2, "proc = subprocess.run(cmd, text=True, capture_output=True)",
         "proc = subprocess.run(cmd, text=True, capture_output=True, timeout=900)")
c8 = src(8)
c8 = sub(c8, 'CHALLENGES_FILE = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json"',
         "CHALLENGES_FILE = CHALLENGES_PATH")
c8 = sub(c8, 'SOLUTIONS_FILE = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_training_solutions.json"',
         'SOLUTIONS_FILE = SOLUTIONS_PATH or "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_solutions.json"')
c8 = sub(c8, 'MODE          = "eval"', "MODE          = RUN_MODE")
# 3. deadline from the first cell: the public cell reads RUN_START_TS / DEADLINE_MIN from globals first
assert 'RUN_START_TS  = globals().get("RUN_START_TS") or time.time()' in c8
assert 'DEADLINE_MIN  = globals().get("DEADLINE_MIN") or 690' in c8
c8 = sub(c8, 'def chat(prompt, max_tokens=120000, api_key=""):',
         'def chat(prompt, max_tokens=65536, api_key="", effort="xhigh"):')
c8 = sub(c8, '"max_tokens": max_tokens,\n        "temperature": 0.0,\n',
         '# Model card thinking-mode sampling, not greedy (build_q38.py change 6).\n'
         '        "temperature": 1.0, "top_p": 0.95, "top_k": 20,\n')
c8 = sub(c8, '"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},\n    }\n',
         '"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},\n    }\n'
         '    if max_tokens:\n        body["max_tokens"] = max_tokens\n'
         '    if effort:\n        body["chat_template_kwargs"]["reasoning_effort"] = effort\n')
c8 = sub(c8, '    with urllib.request.urlopen(req, timeout=_chat_timeout()) as r:\n        response = json.load(r)\n',
         '    with urllib.request.urlopen(req, timeout=_chat_timeout()) as r:\n        response = json.load(r)\n'
         '    _USAGE.append(response.get("usage") or {})\n')
c8 = sub(c8, '            resp = chat(prompt)\n', '            resp = _chat_with_recovery(prompt)\n')
c8 = sub(c8, '                    save_json(submission, submission_file)\n',
         '                    save_json(to_kaggle(submission), submission_file)\n')
c8 = sub(c8, '    save_json(sub, submission_file)\n', '    save_json(to_kaggle(sub), submission_file)\n')
c8 = sub(c8, '    out_dir = Path(out_dir)\n\n    sub = {}\n',
         '    out_dir = Path(out_dir)\n    _TASKS.clear()\n    _TASKS.update(challenges)\n\n    sub = {}\n')
c8 = sub(c8, '    score, correct, total, per, detail = score_submission(submission=sub)\n',
         '    score, correct, total, per, detail = score_kaggle(sub)\n')
c8 = sub(c8, '    solve_challenges(challenges=challenges, n_parallel=n, submission=submission)\n',
         '    solve_challenges(challenges=challenges, n_parallel=n, submission=submission)\n'
         '    for _pass in range(2):   # retry passes while time is left (build_q38.py change 7)\n'
         '        _missing = [t for t in challenges if not (Path(OUTPUT_DIR) / f"result_{t}.json").exists()]\n'
         '        if not _missing or seconds_left() < 1800:\n            break\n'
         '        print(f"[run] retry pass {_pass + 1}: {len(_missing)} tasks without an answer, {_fmt_left()} left")\n'
         '        solve_challenges(challenges={t: challenges[t] for t in _missing}, n_parallel=n, submission=submission)\n')
c8 = c8 + "\n\n" + (HERE / "q38_additions.py").read_text()

c10 = """if RERUN:
    run(mode=RUN_MODE, n=4)
    _probs = validate_kaggle(SUBMISSION_FILE, load_json(CHALLENGES_FILE))
    print("[final] submission format problems:", _probs[:5] if _probs else "none")
    assert not _probs, _probs[:5]
else:
    commit_check()
"""

# The full GPU pipeline runs in a killable child, not inside notebook threads.
# The notebook parent always retains a valid, atomic checkpoint.
c4 = sub(c4, '"--max-num-seqs", "16"', '"--max-num-seqs", "4"')
c4 = c4.replace('start_new_session=True', 'start_new_session=False')
c4 = c4.replace('os.killpg(os.getpgid(proc.pid), signal.SIGTERM)', 'proc.terminate()')

c4 = c4[:c4.index('# Setting the CLI flag alone')] + c4[c4.index('ATTN_BACKEND ='):]
c4 = sub(c4, 'env["VLLM_FORCE_ATTN_BACKEND"] = ATTN_BACKEND',
         '# This vLLM build ignores VLLM_FORCE_ATTN_BACKEND; CLI selects the main backend.')
c4 = sub(c4, 'print(f"VLLM_FORCE_ATTN_BACKEND = {env[\'VLLM_FORCE_ATTN_BACKEND\']}")',
         'print("Main attention backend requested:", ATTN_BACKEND)')
c4 = c4[:c4.index('# --- Verify the backend that actually took effect ---')]
c6 = src(6).replace('time.time() - t0 < 5400', 'time.time() - t0 < 90')
c6 = c6.replace("    print(\"❌ vLLM is not ready — run the 'Launch the vLLM server' cell above first\")",
                 '    raise RuntimeError("vLLM model endpoint did not become ready")')
# Individual task exceptions should not abort all other tasks.
c8 = sub(c8, '            result = _solve_one(tid, challenges[tid], out_dir)\n',
         '            result = _solve_one(tid, challenges[tid], out_dir)\n'
         '        except Exception as error:\n'
         '            result = ("fail", tid, repr(error))\n')
safety = (HERE / "q38_safety.py").read_text()
worker = safety + "\n" + PRELUDE + "\n"
for phase, part in (("install", c2), ("server_start", c4), ("model_ready", c6),
                    ("pipeline", c8), ("inference", c10)):
    worker += (f"\natomic_json({{'phase': {phase!r}, 'time': time.time()}}, "
               "'/kaggle/working/phase.json')\n" + part + "\n")
worker += "\natomic_json({'phase': 'complete', 'time': time.time()}, '/kaggle/working/phase.json')\n"
import ast, hashlib
ast.parse(worker)
worker_hash = hashlib.sha256(worker.encode()).hexdigest()
driver = safety + "\n" + PRELUDE + "\n" + f"WORKER_SHA256 = {worker_hash!r}\nWORKER_SOURCE = {worker!r}\n" + r'''
WORK = Path('/kaggle/working')
WORK.mkdir(parents=True, exist_ok=True)
tasks = json.loads(Path(CHALLENGES_PATH).read_text())
atomic_json(initial_submission(tasks), WORK / 'submission.json')
atomic_json({'phase': 'fallback_written', 'time': time.time()}, WORK / 'phase.json')
# Clear stale proof from a manually restarted notebook before it can be mistaken for this run.
(WORK / 'preflight.json').unlink(missing_ok=True)
worker_env = os.environ.copy()
worker_env['ARC2_START_TS'] = str(RUN_START_TS)
result = supervise(WORKER_SOURCE, WORK,
                   max(1, DEADLINE_MIN * 60 - (time.time() - RUN_START_TS) - 90), env=worker_env)
validate_submission(json.loads((WORK / 'submission.json').read_text()), tasks)
proof_path = WORK / 'preflight.json'
if not RERUN:
    proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
    passed = result['returncode'] == 0 and not result['timed_out'] and proof.get('passed') is True
    proof.update(passed=passed, worker_sha256=WORKER_SHA256, execution=result,
                 scope='operational check only; hidden-run performance unverified')
    atomic_json(proof, proof_path)
    assert passed, 'GPU preflight failed; see q38_worker.log and preflight.json'
else:
    # Preserve completed answers even if installation, vLLM, or a request failed.
    print('[final] valid checkpoint retained; execution status:', result, flush=True)
'''
ast.parse(driver)
cells = [{"cell_type": "markdown", "metadata": {}, "source": [
    "# ARC-2 Qwen3.8 xhigh: bounded run, atomic answers, strict model preflight\n",
    "Derived from Delong Yang's public notebook. Reliability changes require GPU validation; "
    "they do not establish a score improvement.\n"]},
    {"cell_type": "code", "metadata": {}, "source": driver.splitlines(keepends=True),
     "outputs": [], "execution_count": None}]
nb["cells"] = cells
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", DST)
