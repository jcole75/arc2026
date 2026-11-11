# ===========================================================================
# 11) Added 6-Oct-2026 by the Boss's ARC-2 session (see build_q38.py changes 5-8):
#     Kaggle's answer shape, request recovery, server watchdog, commit-run check.
# ===========================================================================
import http.client
import signal
import subprocess
import urllib.error

_TASKS = {}   # every task of the current run, filled by aggregate_to_submission
_USAGE = []   # token usage of each chat() reply


def to_kaggle(sub):
    # Kaggle's shape: {task_id: [{"attempt_1": grid, "attempt_2": grid} for each test input]}.
    # A second guess equal to the first is swapped for a rule-based guess, which is free.
    out = {}
    for tid, task in _TASKS.items():
        n = len(task["test"])
        entry = sub.get(tid) if isinstance(sub.get(tid), dict) else {}
        fb = _fallback_entry(task)
        alts = _fallback_grids(task, max(2, n))
        items = []
        for i in range(n):
            a1 = _normalize_grid(entry.get(f"attempt_{i + 1}")) or fb[f"attempt_{i + 1}"]
            a2 = _normalize_grid(entry.get("attempt_2")) if n == 1 else None
            for cand in (a2, alts[i] if i < len(alts) else None, task["test"][i]["input"], fb["attempt_2"]):
                g = _normalize_grid(cand)
                if g is not None and g != a1:
                    a2 = g
                    break
            else:
                a2 = a1
            items.append({"attempt_1": a1, "attempt_2": a2})
        out[tid] = items
    return out


def validate_kaggle(path, challenges):
    try:
        validate_submission(load_json(path), challenges)
    except (ValueError, TypeError, OSError) as error:
        return [str(error)]
    return []


# Override the public notebook's non-atomic writer and permissive colour/range parser.
save_json = atomic_json
_public_normalize_grid = _normalize_grid

def _normalize_grid(value):
    result = _public_normalize_grid(value)
    return result if valid_grid(result) else None


def score_kaggle(sub, solutions=None):
    # Kaggle's rule: each test output counts once, right if either attempt matches it.
    if solutions is None:
        solutions = load_json(SOLUTIONS_FILE)
    tids = [t for t in sub if t in solutions]
    total = sum(len(solutions[t]) for t in tids)
    correct, detail = 0, {}
    for t in tids:
        hits = sum(1 for i, truth in enumerate(solutions[t])
                   if i < len(sub[t]) and truth in (sub[t][i].get("attempt_1"), sub[t][i].get("attempt_2")))
        correct += hits
        detail[t] = hits
    per = 100.0 / total if total else 0.0
    return per * correct, correct, total, per, detail


def _server_healthy():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _transport_error(e):
    if isinstance(e, urllib.error.HTTPError):
        return e.code >= 500
    return isinstance(e, (urllib.error.URLError, ConnectionError, http.client.HTTPException))


def _chat_with_recovery(prompt):
    # Retry transient transport errors briefly; a dead server cannot recover without a new run.
    for k in range(4):
        try:
            return chat(prompt)
        except Exception as e:
            if proc.poll() is not None or not _transport_error(e) or k == 3 or seconds_left() < 600:
                raise
            print(f"[recover] {type(e).__name__}; waiting for the server, {_fmt_left()} left", flush=True)
            t0 = time.time()
            while time.time() - t0 < 60 and seconds_left() > 600 and not _server_healthy():
                if proc.poll() is not None:
                    raise RuntimeError("vLLM exited; retaining completed answers") from e
                time.sleep(15)


def commit_check():
    # This is an operational check, not a quality benchmark. No fallback counts as a model answer.
    tid = "rotation_canary"
    task = {
        "train": [
            {"input": [[1, 2], [3, 4], [5, 6]], "output": [[5, 3, 1], [6, 4, 2]]},
            {"input": [[0, 7, 0], [8, 0, 9]], "output": [[8, 0], [0, 7], [9, 0]]},
        ],
        "test": [{"input": [[2, 0], [0, 4]]}],
    }
    expected = [[0, 2], [4, 0]]
    text = chat(build_prompt(tid, task))  # same xhigh settings and token budget as scored runs
    parsed_canary = normalize_response(tid, task, text)
    canary_passed = bool(parsed_canary and expected in parsed_canary.get(tid, {}).values())
    proof = {"passed": False, "canary_passed": canary_passed,
             "effort": "xhigh", "max_tokens": 65536, "concurrency": 4}
    save_json(proof, '/kaggle/working/preflight.json')
    assert canary_passed, "Model did not produce the held-out canary answer"

    ev = load_json(f"{ARC_DATA}/arc-agi_evaluation_challenges.json")
    small = sorted(ev, key=lambda t: len(build_prompt(t, ev[t])))[:4]
    assert len(small) == 4, "Four public check tasks required"

    def one(t):
        txt = chat(build_prompt(t, ev[t]))
        return t, normalize_response(t, ev[t], txt)

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(one, small))
    parsed = sum(answer is not None for _, answer in results)
    test = load_json(CHALLENGES_PATH)
    aggregate_to_submission(challenges=test, out_dir="/kaggle/working/no_results")
    problems = validate_kaggle(SUBMISSION_FILE, test)
    proof.update(public_tasks=small, public_parsed=parsed, public_requested=len(small),
                 format_problems=problems, passed=canary_passed and parsed > 0 and not problems)
    save_json(proof, '/kaggle/working/preflight.json')
    print('[check]', proof, flush=True)
    assert proof['passed'], 'No usable public answers or invalid submission; not safe to submit'
