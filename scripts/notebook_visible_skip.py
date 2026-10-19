"""Quota-saving visible run for submission notebooks (build_notebook.py --visible-skip, 2026-10-18).

On the visible (non-rerun) run the first code cell writes a placeholder submission.json and then makes every later
cell an empty cell via an IPython input transformer, so the session ends in minutes. The hidden competition rerun
executes the notebook unchanged. Trade-off: there is no visible canary, so check the build statically before pushing.
"""

from __future__ import annotations

MARKER = "ARC_VISIBLE_SKIP"

HEADER = '''
# Quota saver (build_notebook.py --visible-skip): on the visible run write a placeholder submission and turn every
# later cell into an empty cell; the hidden competition rerun runs the full notebook unchanged.
if not hidden_rerun():
    _roots = [Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"), Path("/kaggle/input/arc-prize-2026-arc-agi-2")]
    _test = next((r / "arc-agi_test_challenges.json" for r in _roots if (r / "arc-agi_test_challenges.json").is_file()), None)
    _tasks = json.loads(_test.read_text()) if _test else {}
    _placeholder = {k: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in v["test"]] for k, v in _tasks.items()}
    Path("/kaggle/working/submission.json").write_text(json.dumps(_placeholder))
    os.environ["{marker}"] = "1"
    print("visible run: placeholder submission written for", len(_placeholder), "tasks; skipping all later cells", flush=True)
    get_ipython().input_transformers_cleanup.append(lambda lines: [])
'''


def convert(notebook: dict, b) -> None:
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    first = b.source(code[0])
    if "def hidden_rerun():" not in first or "import json" not in first or "from pathlib import Path" not in first:
        raise ValueError("first code cell no longer defines hidden_rerun() with json/Path imports")
    head, sep, rest = first.partition("\n\n\ndef prepare_inline_acceptance")
    if not sep:
        raise ValueError("visible-skip anchor missing in the first code cell")
    b.set_source(code[0], head + "\n" + HEADER.replace("{marker}", MARKER) + sep + rest)
    settings = b.literal(notebook, "SETTINGS")
    settings["visible_skip"] = True
    b._set_literal(notebook, "SETTINGS", settings)


def check_contract(notebook: dict, b) -> None:
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    first = b.source(code[0])
    if MARKER not in first or "input_transformers_cleanup" not in first or "if not hidden_rerun():" not in first:
        raise ValueError("visible-skip header missing from the first code cell")
