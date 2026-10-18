"""Offline eval120 validation mode for the ARC-2 chain notebook (team L4 sweep, 2026-10-18).

The built notebook runs the hidden-rerun code path on the public evaluation challenges, with the
whole clock scaled by --validation-time-scale, and scores itself at the end. Everything else is the
submission notebook's code. It refuses to run as a real competition rerun: never submit it.
"""

from __future__ import annotations

TEST_FILE = "arc-agi_test_challenges.json"
EVAL_FILE = "arc-agi_evaluation_challenges.json"
MARKER = "ARC_VALIDATION_EVAL120"

HEADER = '''
# Offline validation mode (build_notebook.py --validation-eval120): the hidden-rerun path on the public
# evaluation challenges with a scaled clock. Refuses to run as a real competition rerun.
if hidden_rerun() and os.environ.get("{marker}") != "1":
    raise RuntimeError("eval120 validation notebook must never be submitted")
os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
os.environ["{marker}"] = "1"
'''

SCORER = '''

def _score_validation_eval120():
    roots = [Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"), Path("/kaggle/input/arc-prize-2026-arc-agi-2")]
    solutions_path = next(root / "arc-agi_evaluation_solutions.json" for root in roots
                          if (root / "arc-agi_evaluation_solutions.json").is_file())
    solutions = json.loads(solutions_path.read_text())

    def score(path):
        if not Path(path).is_file():
            return None
        sub = json.loads(Path(path).read_text())
        outputs = first = any_two = task_sum = 0.0
        for task, truths in solutions.items():
            hits = 0
            for index, truth in enumerate(truths):
                try:
                    pair = sub[task][index]
                except (KeyError, IndexError, TypeError):
                    pair = {}
                a1, a2 = pair.get("attempt_1"), pair.get("attempt_2")
                outputs += 1
                first += a1 == truth
                hits += (a1 == truth) or (a2 == truth)
            any_two += hits
            task_sum += hits / len(truths)
        return {"outputs": int(outputs), "attempt_1": int(first), "pass_at_2": int(any_two),
                "per_output_pct": round(100 * any_two / outputs, 2),
                "per_task_pct": round(100 * task_sum / len(solutions), 2)}

    report = {"run_id": SETTINGS["run_id"], "time_scale": {scale!r},
              "final": score(ROOT_SUBMISSION), "nvarc_only": score("/kaggle/working/nvarc_submission.json"),
              "status": STATE.get("status"), "elapsed_seconds": round(time.time() - STARTED, 1)}
    Path("/kaggle/working/VALIDATION_SCORE.json").write_text(json.dumps(report, indent=2) + "\\n")
    print("VALIDATION_SCORE " + json.dumps(report), flush=True)


if os.environ.get("{marker}") == "1":
    _score_validation_eval120()
'''


def convert(notebook: dict, scale: float, b) -> None:
    """Patch a built notebook in place; b is the build_notebook module (source/set_source helpers)."""
    if not 0.05 <= scale <= 1.0:
        raise ValueError("validation time scale must be within 0.05..1.0")
    total = int(round(12 * 3600 * scale))
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]

    first = b.source(code[0])
    if "def hidden_rerun():" not in first:
        raise ValueError("first code cell no longer defines hidden_rerun()")
    head, sep, rest = first.partition("\n\n\ndef prepare_inline_acceptance")
    if not sep:
        raise ValueError("validation anchor missing in the first code cell")
    b.set_source(code[0], head + "\n" + HEADER.format(marker=MARKER) + sep + rest)

    replaced = {"test_file": 0, "clock": 0}
    for cell in code:
        text = b.source(cell)
        new = text.replace(TEST_FILE, EVAL_FILE)
        replaced["test_file"] += text.count(TEST_FILE)
        replaced["clock"] += new.count("12 * 3600")
        new = new.replace("12 * 3600", str(total))  # validation clock: 12 h x scale
        if new != text:
            b.set_source(cell, new)
    if replaced["test_file"] < 5 or replaced["clock"] < 4:
        raise ValueError(f"validation patch found fewer anchors than expected: {replaced}")

    settings = b.literal(notebook, "SETTINGS")
    settings["hidden_max_seconds"] = round(float(settings["hidden_max_seconds"]) * scale, 1)
    settings["validation_eval120_time_scale"] = scale
    settings["run_id"] += f"_val120x{scale:g}"
    b._set_literal(notebook, "SETTINGS", settings)

    last = b._one_cell(notebook, lambda s: s.startswith("# Run the configured ARC solver"))
    b.set_source(last, b.source(last).rstrip("\n") + "\n" + SCORER.replace("{scale!r}", repr(scale)).replace("{marker}", MARKER))
    notebook["metadata"]["validation_eval120"] = {"time_scale": scale, "total_seconds": total, **replaced}


def check_contract(notebook: dict, b) -> None:
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and TEST_FILE in b.source(cell):
            raise ValueError("validation notebook still references the hidden test file")
    text = "".join(b.source(c) for c in notebook["cells"] if c["cell_type"] == "code")
    for needle in ("must never be submitted", "_score_validation_eval120()", MARKER):
        if needle not in text:
            raise ValueError(f"validation contract missing: {needle}")
