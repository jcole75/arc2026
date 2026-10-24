#!/usr/bin/env python3
"""Build the Flash-Next-only entry (Son, 24-Oct: "do FN alone then. Build it"): no NVARC, Flash-Next gets the clock.

It starts from the s56h C27 entry (notebook_fnx_s48.py --stack s56h: stack56k + the hadacore fix, the full scheduler)
and keeps only what Flash-Next runs:
  setup     a first cell of its own: the shared 12-hour clock file (visible runs: the four-task public panel and a
            4,200 s clock), and a complete zero-grid bank written as submission.json, c25_initial_fallback.json and
            nvarc_submission.json. C25's controller merges into that bank; with [[0]] in every slot (never kept), the
            merge's slot order (LLM first, bank top, LLM follow-up, bank second) gives both slots to Flash-Next.
  settings  s56h's SETTINGS with fnx_only=True (C27 skips the NVARC process receipt), direct_followup_gate=False (no
            NVARC top to gate on: with the zero bank the gate would skip every follow-up and every rerun)
  sources   the inline runtime cells of the s56h entry (direct_arm.py, the system prompt, c23c-c27, the speed check),
            with their original SHA-256 checks; no NVARC solver, ARCsmith or OpenCode sources
  prompt    Jack's minimal prompt (24-Oct harness rounds 1-3: -15 to -19% thinking tokens, solves >= the ARC Prize
            prompt; scripts/fnx_prompt_minimal.txt, inline, cfg direct_template -> C27 swaps the client's --template)
  final     the C27 controller over the whole clock (hidden: start + hidden_max_seconds - reserve, ~11.6 h of
            Flash-Next), then on visible runs a five-check acceptance of the Flash-Next-only path
Inputs: <owner>/arc2fnx-s56h-bundle, the public hybrid, kernel outputs arc2fnx-venv-vllm030, arc2fnx-s48-overlay-build
and arc2fnx-s56k-cache (s56h launches s56k's argv). No NVARC model or Unsloth patch kernel.
Writes notebooks/<SLUG>.ipynb (+ .kernel-metadata.json) and the push dir (default jobs/fnx_s48_kaggle/_kaggle/entryfnx
in arc2-vllm-fnx).
Usage: python scripts/notebook_fnx_only.py [--owner sonphamorg] [--push-dir DIR]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_notebook as api  # noqa: E402
import notebook_flashnext_vllm as nfv  # noqa: E402

SLUG = "arc2026-fnx-only-s56h-v030-20261024"
BASE_SLUG = "arc2026-nvarc38-fnx-s56h-v030-20261024"
KEEP = ("scripts/direct_arm.py", "scripts/arcprize_system_prompt.txt", "scripts/c23c_flashnext_budget.py",
        "scripts/c24_sglang_canary.py", "scripts/c24_sglang_prune.py", "scripts/c25_flashnext_runtime.py",
        "scripts/c26_flashnext_vllm_runtime.py", "scripts/c27_fnx_s48_runtime.py", "scripts/fnx_s48_speedcheck.py")
INLINE = "/kaggle/working/nvarc_opencode_l4_readable_20260922/bundle"

DESCRIPTION = """# Flash-Next only (no NVARC) / stock vLLM 0.30 (C27 stack56h, 56 lanes)

Flash-Next gets all four L4s for the whole clock (about 11.6 h of serving) and both
answer slots. Serving: stack56k (keep-340 equal-tau mask, INT8 dense / lm_head / HC,
skip-4 fused refill, host embedding, Triton W8A16, DP2 x TP2 + EP4, INT4 KV with
1,248-token blocks, top-64 logits, P2P collectives, 2048-token chunks, decode-only
graphs, host PLE) plus the hadacore row-padding fix for the INT4 KV write
(vllm-project/vllm#63514).

Scheduler: smallest tasks first; a first answer is cut at 65,536 tokens only while
fresh puzzles wait, otherwise it thinks on in place (up to 24 long lanes) with the
answer forced before the 98,304 context limit. Then unanswered puzzles play on (a cut
one continues its own reasoning, answer forced at the limit), then answered puzzles get
a second attempt, fewest first-pass thinking tokens first. Slots: attempt 1's answer,
then attempt 2's; when they agree, a follow-up answer ("suppose it is wrong").

Prompt: the minimal one ("Find the transformation that maps each input grid to its
output grid, and apply it to the test input. Answer with the output grid only."), which
used 15-19% fewer thinking tokens than the ARC Prize prompt at equal or better solves.

A complete zero-grid submission is written in the first cell, before any install or
model. Public runs: four public evaluation tasks with no-thinking requests, then a
full-lane speed check on the public eval tasks (written under the run directory only).
"""

SETUP = '''"""Flash-Next only (no NVARC): the shared clock, the public panel on visible runs, and a complete zero-grid bank
(submission.json) that the Flash-Next controller merges its answers into."""
import json
import os
import time
from pathlib import Path

WORKING = Path('/kaggle/working')
WORKING.mkdir(parents=True, exist_ok=True)
PUBLIC_TASK_IDS = ['0934a4d8', '36a08778', '981571dc', 'aa4ec2a5']
ROOTS = [Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2'), Path('/kaggle/input/arc-prize-2026-arc-agi-2')]


def hidden_rerun():
    return os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() not in {'', '0', 'false', 'no', 'off'}


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value) + '\\n')
    temporary.replace(path)


STARTED = time.time()
if hidden_rerun():
    CHALLENGES = next(root / 'arc-agi_test_challenges.json' for root in ROOTS
                      if (root / 'arc-agi_test_challenges.json').is_file())
    INLINE_VALIDATION_INFO = {'enabled': False, 'started_unix': STARTED}
    TOTAL_SECONDS = 12 * 3600
else:
    source = next(root / 'arc-agi_evaluation_challenges.json' for root in ROOTS
                  if (root / 'arc-agi_evaluation_challenges.json').is_file())
    tasks = json.loads(source.read_text())
    directory = WORKING / 'inline_acceptance'
    directory.mkdir(parents=True, exist_ok=True)
    CHALLENGES = directory / 'public_evaluation_challenges.json'
    atomic_json(CHALLENGES, {key: {'train': tasks[key]['train'], 'test': [{'input': q['input']} for q in tasks[key]['test']]}
                             for key in PUBLIC_TASK_IDS})
    INLINE_VALIDATION_INFO = {'enabled': True, 'kind': 'fnx_only', 'started_unix': STARTED, 'max_seconds': 4200,
                              'challenge_path': str(CHALLENGES), 'source': str(source), 'task_ids': PUBLIC_TASK_IDS,
                              'scope': 'four public evaluation tasks: integration check of the Flash-Next-only entry'}
    TOTAL_SECONDS = INLINE_VALIDATION_INFO['max_seconds']
    del tasks
atomic_json(WORKING / 'nvarc_opencode_clock.json', {
    'format_version': 2, 'start': STARTED, 'hard_stop': STARTED + TOTAL_SECONDS, 'total_seconds': TOTAL_SECONDS,
    'deadline_started_in_first_execution_cell': True, 'deadline_source': 'fnx-only-first-cell'})
challenges = json.loads(Path(CHALLENGES).read_text())
ZERO_BANK = {t: [{'attempt_1': [[0]], 'attempt_2': [[0]]} for _ in task['test']] for t, task in challenges.items()}
for name in ('c25_initial_fallback.json', 'submission.json', 'nvarc_submission.json'):
    atomic_json(WORKING / name, ZERO_BANK)
print('Flash-Next only:', 'hidden' if hidden_rerun() else 'visible', 'run; complete zero-grid bank for',
      len(ZERO_BANK), 'tasks; clock', TOTAL_SECONDS, 's', flush=True)
'''

FINAL = '''# Flash-Next only: the C27 controller over the whole clock; its answers fill both slots of the zero-grid bank.
import hashlib
import sys
for _name, _expected in INLINE_SOURCE_SHA256.items():
    if hashlib.sha256((INLINE_ROOT / _name).read_bytes()).hexdigest() != _expected:
        raise RuntimeError('inline source hash mismatch: ' + _name)
sys.path.insert(0, str(INLINE_ROOT / 'scripts'))
from c27_fnx_s48_runtime import run as run_flashnext
STATE = run_flashnext(SETTINGS, INLINE_VALIDATION_INFO, INLINE_ROOT)
FINAL_SUBMISSION = json.loads((WORKING / 'submission.json').read_text())
FILLED = sum(1 for rows in FINAL_SUBMISSION.values() for row in rows for g in row.values() if g != [[0]])
print('Flash-Next only: status', STATE.get('status'), '| non-placeholder slots', FILLED, flush=True)
if INLINE_VALIDATION_INFO.get('enabled'):
    _journal = WORKING / SETTINGS['run_id'] / 'direct' / 'records.jsonl'
    _rows = [json.loads(l) for l in _journal.read_text().splitlines() if l.strip()] if _journal.is_file() else []
    _checks = {
        'runner_succeeded': STATE.get('status') == 'competition_predictions_banked',
        'all_tasks_published': set(FINAL_SUBMISSION) == set(challenges) and all(
            len(FINAL_SUBMISSION[t]) == len(challenges[t]['test']) for t in challenges),
        'direct_produced_parsed_answer': any(r.get('parsed') is True for r in _rows),
        'direct_filled_a_slot': FILLED > 0,
        'within_public_clock': time.time() - INLINE_VALIDATION_INFO['started_unix'] <= INLINE_VALIDATION_INFO['max_seconds'] + 30,
    }
    _report = {'passed': all(_checks.values()), 'checks': _checks, 'filled_slots': FILLED, 'state': STATE}
    (WORKING / 'INLINE_ACCEPTANCE.json').write_text(json.dumps(_report, indent=2) + '\\n')
    print('INLINE ACCEPTANCE:', json.dumps({'passed': _report['passed'], 'checks': _checks}), flush=True)
elif STATE.get('status') == 'error':
    print('Flash-Next phase failed; the complete zero-grid bank stands:', STATE.get('error'))
'''


def source(cell) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="sonphamorg")
    ap.add_argument("--push-dir", type=Path,
                    default=Path(r"D:\codex-work\arc2-vllm-fnx\jobs\fnx_s48_kaggle\_kaggle\entryfnx"))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:  # the s56h entry, built fresh: its inline sources and settings
        subprocess.run([sys.executable, str(HERE / "notebook_fnx_s48.py"), "--stack", "s56h", "--owner", a.owner,
                        "--push-dir", str(Path(tmp) / "push")], check=True, capture_output=True)
    base = json.loads((ROOT / "notebooks" / f"{BASE_SLUG}.ipynb").read_text(encoding="utf-8"))
    cells = base["cells"]
    sha_cell = next(c for c in cells if source(c).startswith("# Exact checksums of the readable source cells."))
    sha_all = ast.literal_eval(source(sha_cell).split("INLINE_SOURCE_SHA256 = ", 1)[1].strip())
    files = {}
    for c in cells:
        m = re.match(r"%%writefile\s+(\S+)\n", source(c))
        if m and m.group(1).startswith(INLINE + "/"):
            rel = m.group(1)[len(INLINE) + 1:]
            if rel in KEEP:
                files[rel] = c
    missing = set(KEEP) - set(files)
    if missing:
        raise SystemExit(f"s56h entry lacks inline sources {sorted(missing)}")
    cfg = api.literal(base, "SETTINGS")
    prompt = (HERE / "fnx_prompt_minimal.txt").read_text(encoding="utf-8")
    prompt_rel = "scripts/fnx_prompt_minimal.txt"
    # visible_tail False + a 5-minute speed check (Son, 24-Oct: shorter rehearsals); the hidden run is unchanged
    cfg.update(run_id=SLUG, fnx_only=True, direct_followup_gate=False, direct_template=prompt_rel,
               visible_tail=False, visible_speed_minutes=5,  # fnx_s48_speedcheck.py skips windows under 5 min
               fnx_config="stack56h, Flash-Next only (s48_config.py in the bundle dataset)")
    settings_cell = next(c for c in cells if "SETTINGS = {" in source(c) and "flashnext-vllm" in source(c))
    settings_text = nfv.settings_source(cfg)
    assert "'fnx_only': True" in settings_text and "'direct_followup_gate': False" in settings_text
    sha = {rel: sha_all[rel] for rel in KEEP}
    sha[prompt_rel] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    prompt_cell = code(f"%%writefile {INLINE}/{prompt_rel}\n" + prompt)
    inline_cell = (f"from pathlib import Path\nINLINE_ROOT = Path({INLINE!r})\n"
                   f"INLINE_SOURCE_SHA256 = {json.dumps(sha, indent=1)}\n"
                   "for relative_name in INLINE_SOURCE_SHA256:\n"
                   "    (INLINE_ROOT / relative_name).parent.mkdir(parents=True, exist_ok=True)\n")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": DESCRIPTION.splitlines(keepends=True)},
                    code(SETUP), dict(settings_cell, source=settings_text.splitlines(keepends=True), outputs=[],
                                      execution_count=None),
                    code(inline_cell)] + [dict(files[rel], outputs=[], execution_count=None) for rel in KEEP]
                   + [prompt_cell, code(FINAL)],
          "metadata": base["metadata"], "nbformat": base["nbformat"], "nbformat_minor": base["nbformat_minor"]}
    nb["metadata"] = {k: v for k, v in base["metadata"].items() if k in ("kernelspec", "language_info")}
    meta = dict(id=f"{a.owner}/{SLUG}", title=SLUG, code_file=SLUG + ".ipynb", language="python",
                kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                machine_shape="NvidiaL4", docker_image=json.loads((ROOT / "notebooks" / f"{BASE_SLUG}.kernel-metadata.json")
                                                                    .read_text())["docker_image"],
                dataset_sources=[f"{a.owner}/arc2fnx-s56h-bundle", nfv.HYBRID], model_sources=[],
                kernel_sources=[f"{a.owner}/arc2fnx-venv-vllm030", f"{a.owner}/arc2fnx-s48-overlay-build",
                                f"{a.owner}/arc2fnx-s56k-cache"],
                competition_sources=["arc-prize-2026-arc-agi-2"])
    out = ROOT / "notebooks" / f"{SLUG}.ipynb"
    out.write_bytes(api.notebook_bytes(nb))
    out.with_suffix(".kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.rmtree(a.push_dir, ignore_errors=True)
    a.push_dir.mkdir(parents=True)
    shutil.copy2(out, a.push_dir / out.name)
    (a.push_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"notebook": str(out), "push_dir": str(a.push_dir), "cells": len(nb["cells"]),
                      "inline_sources": list(sha), "settings": {k: cfg[k] for k in (
                          "fnx_only", "direct_followup_gate", "llm_streams", "hidden_max_seconds",
                          "hidden_archive_reserve_seconds", "direct_tail_priority", "direct_tail_max_tries",
                          "direct_template", "visible_tail", "visible_speed_minutes")},
                      "kernel_metadata": meta}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
