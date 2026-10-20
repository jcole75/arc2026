"""
Author: Claude Opus 5.5 Medium (guards option, 15-Oct-2026); earlier versions by Dr. Opus (Claude)
Date: 15-October-2026
PURPOSE: Build arc2-public3389-plus.ipynb (or, with --guards, arc2-public3389-guard.ipynb) from the untouched
  public 33.89 NVARC-family notebook by checked text replacements. Feeds the Kaggle kernel markbarney/arc2-public3389-plus.
SRP/DRY check: Pass - guard logic is read from ../replay/nvarc_guard_replay.py, not duplicated by hand.

Build arc2-public3389-plus.ipynb from the untouched public notebook.

Every change is a checked text replacement on the original cells, so the diff
against the public 33.89 notebook stays readable. Additions:

1. Time-aware task budget: each task gets a fair share of the remaining clock
   (instead of a fixed 1200 s), clamped, and never past the global end time.
   Test-time training is left exactly as in the original.
2. Smallest tasks first: time they leave unused flows to the bigger tasks later,
   and if the clock runs short it is the biggest (least often solved) tasks that
   get squeezed.
3. Wider decode batches: augmentations whose prompts have the same token
   length are decoded together, up to 8 at a time for prompts that fit.
   Decoding is memory-bound, so a wider batch costs little extra time.
4. A second set of 16 decode augmentations, run only if the task budget allows.
5. One task crashing (out of memory etc.) no longer kills its whole GPU worker.
6. No blank answers: any attempt still [[0]] falls back to the test input.
7. With --validate-all, commit runs (not the competition rerun) score all 120
   evaluation tasks so a saved version doubles as a full measurement.

8. With --guards (15-Oct-2026, Claude Opus 5.5 Medium), Kajetan Schweighofer's symbolic guards demote
   candidates that break a regularity all demo pairs share, after NVARC's own ranking and before the top two
   are taken. The guard code is copied in from ../replay/nvarc_guard_replay.py (single source); the
   dropped-colour guard is left out (5% wrong on the training set). Writes arc2-public3389-guard.ipynb so
   the submitted version-3 notebook stays reproducible. Offline replay: one puzzle gained, none lost.

Run: python3 build_plus.py [--validate-all] [--guards]
"""
import json
import pathlib
import sys

VALIDATE_ALL = "--validate-all" in sys.argv
# Version 3 (with the extra pass) scored 30.97 against the base 33.89; --no-extra-pass drops it.
EXTRA_PASS = "--no-extra-pass" not in sys.argv

HERE = pathlib.Path(__file__).parent
SRC = HERE / "arc2-public3389.ipynb"
GUARDS = "--guards" in sys.argv
DST = HERE / ("arc2-public3389-guard.ipynb" if GUARDS else "arc2-public3389-plus.ipynb")


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} match(es), found {n}: {old[:80]!r}"
    return text.replace(old, new)


nb = json.loads(SRC.read_text())
cells = [''.join(c["source"]) for c in nb["cells"]]

# --- cell 0: description -------------------------------------------------
cells[0] = (
    "# ARC-AGI-2 — public 33.89 notebook plus scheduling additions\n\n"
    "Derived from mikelou1's \"ARC AGI2 LB33.89 Minimal Perfpatch\" (itself from the NVARC 2025 "
    "winning solution and koushikrudra's \"Failed in AIMO\" baseline). Model, training, decoding "
    "threshold and answer ranking are unchanged. Added: a time-aware per-task budget, smallest tasks "
    "first, wider decode batches, a second decode pass when time allows, a per-task crash guard, and "
    "a fallback so no answer is left blank."
)

# --- cell 1: clock + validation flag -------------------------------------
# Kaggle mounts inputs at different paths for notebooks pushed from the API than for
# notebooks run in the editor. Find the competition files and the model wherever they are.
cells[1] = cells[1] + """

# Locate inputs: API-pushed notebooks mount the competition and model at different paths.
import glob
import os

def _find_dir(marker, must_contain=""):
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{marker}", recursive=True)
            if must_contain in p.lower()]
    return sorted(hits, key=len)[0] if hits else None

ARC_DATA_DIR = _find_dir("arc-agi_test_challenges.json") or "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
ARC_MODEL_DIR = _find_dir("config.json", "qwen3_4b_grids15_sft139") or "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"
os.environ["ARC_DATA_DIR"] = ARC_DATA_DIR
os.environ["ARC_MODEL_DIR"] = ARC_MODEL_DIR
print("data:", ARC_DATA_DIR, sorted(os.listdir(ARC_DATA_DIR)) if os.path.isdir(ARC_DATA_DIR) else "MISSING")
print("model:", ARC_MODEL_DIR, os.path.isdir(ARC_MODEL_DIR))"""

if VALIDATE_ALL:
    cells[1] = sub(
        cells[1],
        "global_end_time = time.time() + 12 * 3600 - 600",
        "global_end_time = time.time() + 12 * 3600 - 600\n\n"
        "# Commit runs score every evaluation task (the competition rerun ignores this).\n"
        "import os\n"
        "os.environ[\"ARC_VALIDATE_ALL\"] = \"1\"",
    )

# --- cell 5: solver -------------------------------------------------------
s = cells[5]

s = sub(
    s,
    "def worker(rank, queue, end_time):\n",
    '''MIN_TASK_SECONDS = 420
EXTRA_PASS = __EXTRA_PASS__
MAX_TASK_SECONDS = 2400
NUM_WORKERS = 4


def make_decode_batches(ds, tokenizer, formatter, max_tokens_wide=4096):
    """Group decode augmentations into batches of equal prompt length.

    The DFS decoder needs one shared position per batch, so every prompt in a
    batch must have the same token count. Groups keep the baseline's priority
    order (first-listed keys first) and hold up to 8 prompts when they are short
    enough, 4 otherwise.
    """
    test_id_to_subkeys = defaultdict(list)
    for subkey in sorted(ds.keys):
        test_id = subkey.split(".")[0].split("_")[1]
        test_id_to_subkeys[test_id].append(subkey)

    # Baseline priority: per test, non-transposed pairs first, then transposed.
    ordered = []
    for offsets in ([0, 4], [2, 6]), ([8, 12], [10, 14]):
        for test_id, subkeys in test_id_to_subkeys.items():
            for pair in offsets:
                for offset in pair:
                    ordered.extend(subkeys[offset:offset+2])

    by_len = defaultdict(list)
    tokens = {}
    for subkey in ordered:
        tokens[subkey] = tokenizer.encode(ds.get(subkey, formatter)["input"])
        by_len[(subkey.split(".")[0], len(tokens[subkey]))].append(subkey)

    batches = []
    for (_, length), subkeys in by_len.items():
        width = 8 if length <= max_tokens_wide else 4
        for i in range(0, len(subkeys), width):
            batches.append(subkeys[i:i+width])
    rank_of = {k: i for i, k in enumerate(ordered)}
    batches.sort(key=lambda b: rank_of[b[0]])
    return batches, tokens


def worker(rank, queue, end_time):
''',
)

# Task budget, computed right after the task is taken off the queue.
s = sub(
    s,
    "        start_time = time.time()\n        \n        torch.cuda.reset_peak_memory_stats()\n",
    '''        start_time = time.time()

        # Fair share of the remaining clock. The queue also holds one stop marker per worker.
        tasks_left = max(0, queue.qsize() - NUM_WORKERS) + NUM_WORKERS
        fair_share = NUM_WORKERS * (end_time - start_time) / tasks_left
        task_budget = min(max(fair_share, MIN_TASK_SECONDS), MAX_TASK_SECONDS)
        task_end = min(end_time, start_time + task_budget)
        print(f"[Rank {rank}] {key}: budget {task_budget:.0f}s (fair share {fair_share:.0f}s)")

        try:
          _task_body_marker = None
        except Exception:
          pass
        torch.cuda.reset_peak_memory_stats()
''',
)

# Everything from the marker to the end of the task loop moves inside a try block.
head, body = s.split("        try:\n          _task_body_marker = None\n        except Exception:\n          pass\n")
body_lines = body.split("\n")
body = "\n".join(("    " + l) if l.strip() else l for l in body_lines)
s = (
    head
    + "        try:\n"
    + body.rstrip()
    + '''
        except Exception as e:
            print(f"[Rank {rank}] FAILED {key}: {type(e).__name__}: {str(e)[:300]}")
            gc.collect()
            torch.cuda.empty_cache()
'''
)


# Replace the fixed batch layout with equal-length wide batches over two augmentation sets.
old_start = "            eval_ds = puzzle_ds_multi.augment(n=2, seed=2)\n"
old_end = "            with torch.inference_mode():\n"
i0, i1 = s.index(old_start), s.index(old_end)
s = s[:i0] + '''            eval_ds = puzzle_ds_multi.augment(n=2, seed=2)
            eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)
            batches, prompt_tokens = make_decode_batches(eval_ds, tokenizer, formatter)

            # Second pass with fresh colour permutations; only reached if the budget allows.
            # The ".run1" suffix is a no-op for invert_mod and keeps keys and files distinct.
            extra_ds = puzzle_ds_multi.augment(n=2, seed=3)
            extra_ds = extra_ds.cut_to_len(formatter=formatter, name="input", max_len=max_seq_length-max_new_tokens)
            extra_ds = ArcDataset(
                queries={f"{k}.run1": extra_ds.queries[k] for k in extra_ds.keys},
                keys=[f"{k}.run1" for k in extra_ds.keys],
            )
            extra_batches, extra_tokens = make_decode_batches(extra_ds, tokenizer, formatter)
            eval_ds = ArcDataset.append(eval_ds, extra_ds)
            first_pass = len(batches)
            if EXTRA_PASS:
                batches += extra_batches
            prompt_tokens.update(extra_tokens)
            batches_done = 0

''' + s[i1:]

s = sub(
    s,
    '''                    spend_time = time.time() - start_time
                    if spend_time > 1200 or time.time() > end_time:''',
    '''                    spend_time = time.time() - start_time
                    if time.time() > task_end:''',
)
s = sub(
    s,
    '''                    tokens = []
                    for subkey in subkeys:
                        data = eval_ds.get(subkey, formatter)
                        tokens.append(tokenizer.encode(data["input"]))

                    dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)
''',
    '''                    tokens = [prompt_tokens[subkey] for subkey in subkeys]

                    dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, task_end)
                    batches_done += 1
                    print(f"[Rank {rank}] {key}: batch {batches_done}/{len(batches)} width {len(subkeys)} done at {time.time() - start_time:.0f}s"
                          + (" (first pass complete)" if batches_done == first_pass else ""))
''',
)
s = sub(
    s,
    '''            spend_time = time.time() - start_time
            print(f"[Rank {rank}] finished {key} in {spend_time:.1f}s")''',
    '''            spend_time = time.time() - start_time
            print(f"[Rank {rank}] finished {key} in {spend_time:.1f}s, decode batches {batches_done}/{len(batches)}")''',
)
s = s.replace("__EXTRA_PASS__", str(EXTRA_PASS))
cells[5] = s

# --- cell 6: starter — biggest first, optional full validation -----------
st = cells[6]
st = sub(
    st,
    '''    for key in sorted(data.keys()):
        if not rerun_mode:
            if key not in ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]:
                continue
        queue.put(key)''',
    '''    def task_cells(task):
        grids = [g for ex in task["train"] for g in ex.values()] + [ex["input"] for ex in task["test"]]
        return sum(len(g) * len(g[0]) for g in grids if len(g))

    # Smallest tasks first: unused time from quick tasks flows to the larger ones later.
    validate_all = bool(os.getenv("ARC_VALIDATE_ALL"))
    for key in sorted(data.keys(), key=lambda k: (task_cells(data[k]), k)):
        if not rerun_mode and not validate_all:
            if key not in ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]:
                continue
        queue.put(key)''',
)
cells[6] = st

# --- cell 8: fallback so no attempt is left blank ------------------------
fs = cells[8]
fs = sub(
    fs,
    '''with open("submission.json", "w") as f:
    json.dump(submission, f)
''',
    '''# No blank answers: any attempt still at the [[0]] placeholder falls back to the test input.
n_fallback = 0
for k, rows in submission.items():
    for i, row in enumerate(rows):
        for a in ("attempt_1", "attempt_2"):
            if row[a] == [[0]]:
                row[a] = data.queries[k]["test"][i]["input"]
                n_fallback += 1
print(f"*** Fallback attempts filled: {n_fallback}")

with open("submission.json", "w") as f:
    json.dump(submission, f)
''',
)
cells[8] = fs

# --- cell 8 (--guards): demote candidates that break demo-wide regularities ----
if GUARDS:
    src = (HERE.parent / "replay" / "nvarc_guard_replay.py").read_text()
    guard_src = src[src.index("# ---------------- Symbolic guards"):src.index("# ---------------- replay")]
    cells[8] = sub(
        cells[8],
        "submission = data.get_submission(decoder.run_selection_algo())\n",
        "import collections\nimport numpy as np\nfrom fractions import Fraction\n\n" + guard_src
        + '''
selected = decoder.run_selection_algo()
guard_stats = collections.Counter()
for k, ranked in selected.items():
    tid, nr = k.split("_")
    q = data.queries[tid]
    selected[k] = apply_guards(ranked, derive_guards(q["train"], ("drop",)),
                               np.asarray(q["test"][int(nr)]["input"]), guard_stats)
print("*** Guard demotions:", dict(guard_stats))
submission = data.get_submission(selected)
''',
    )

# Every hardcoded input path goes through the located directories.
DATA_LIT = '"/kaggle/input/competitions/arc-prize-2026-arc-agi-2/'
DATA_DEF = 'ARC_DATA = os.environ.get("ARC_DATA_DIR", "/kaggle/input/competitions/arc-prize-2026-arc-agi-2")\n'
for i in (5, 6, 8):
    assert DATA_LIT in cells[i], i
    cells[i] = cells[i].replace(DATA_LIT, 'ARC_DATA + "/')
cells[5] = sub(cells[5], "logging.disable(logging.WARNING)\n", "logging.disable(logging.WARNING)\n\n" + DATA_DEF)
cells[6] = sub(cells[6], "import torch.multiprocessing as mp\n", "import torch.multiprocessing as mp\n\n" + DATA_DEF)
cells[8] = sub(cells[8], "from arc_decoder import ArcDecoder\n", "from arc_decoder import ArcDecoder\n\n" + DATA_DEF)
cells[5] = sub(cells[5], 'model_name="/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1",',
               'model_name=os.environ.get("ARC_MODEL_DIR", "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"),')

for c, text in zip(nb["cells"], cells):
    c["source"] = text.splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None

DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", DST)
