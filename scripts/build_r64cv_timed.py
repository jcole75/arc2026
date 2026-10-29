#!/usr/bin/env python3
"""Timed TEST builds of two r64cv entries (29-Oct): Son's two candidates for the 29-Oct submission, on the full public
evaluation set under the hidden run's clock per task (6 h for 120 tasks), so both are scored like for like against
46.81 (NVARC aug 6 + FN D3 on the same clock). Never submit these builds.

  nvarc  arc2026-fnx-r64cv-nvarc-a6-timed6h-20261029   from arc2026-nvarc38-fnx-r64cv-v030-20261029
         + the timed fly build's TEST cell, NVARC aug-6 settings.py and settings guard (cells 2, 7, 18 of
           arc2026-fnx-r64fly-nvarc-a6-timed6h-20261028; they differ from 46.39 only by the aug / timed lines)
  x2     arc2026-fnx-only-r64cvx2-timed6h-20261029     from arc2026-fnx-only-r64cvx2-v030-20261029
         + a TEST cell after the first cell: the visible run's panel = every public evaluation task, clock 6 h
  both   SETTINGS: visible caps lifted to the hidden values (65,536 tokens, xhigh), timed_visible_seconds, the visible
         speed probe off, the visible tail on (the entries skip it on their short visible run)

  python scripts/build_r64cv_timed.py
"""
import copy
import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
FLY = "arc2026-fnx-r64fly-nvarc-a6-timed6h-20261028"
T = 21600
FN_TEST_CELL = f"""# TEST build: visible mode on the FULL public evaluation set with the hidden run's clock per task ({T // 3600} h for 120
# tasks), so Flash-Next only runs the whole pipeline (first pass, tail, independent second runs) as the hidden run
# would. The hidden rerun never enters this branch. Never submit this build.
if INLINE_VALIDATION_INFO.get('enabled'):
    _tasks = json.loads(Path(INLINE_VALIDATION_INFO['source']).read_text())
    _keys = sorted(_tasks)
    atomic_json(Path(CHALLENGES), {{k: {{'train': _tasks[k]['train'], 'test': [{{'input': q['input']}} for q in _tasks[k]['test']]}}
                                   for k in _keys}})
    INLINE_VALIDATION_INFO.update(task_ids=_keys, max_seconds={T},
                                  scope='TIMED TEST: full public evaluation set, hidden-run direct caps, Flash-Next only')
    TOTAL_SECONDS = INLINE_VALIDATION_INFO['max_seconds']
    atomic_json(WORKING / 'nvarc_opencode_clock.json', {{
        'format_version': 2, 'start': STARTED, 'hard_stop': STARTED + TOTAL_SECONDS, 'total_seconds': TOTAL_SECONDS,
        'deadline_started_in_first_execution_cell': True, 'deadline_source': 'fnx-only-timed-test'}})
    challenges = json.loads(Path(CHALLENGES).read_text())
    ZERO_BANK = {{t: [{{'attempt_1': [[0]], 'attempt_2': [[0]]}} for _ in task['test']] for t, task in challenges.items()}}
    for _name in ('c25_initial_fallback.json', 'submission.json', 'nvarc_submission.json'):
        atomic_json(WORKING / _name, ZERO_BANK)
    del _tasks
    print('TIMED TEST PANEL:', len(_keys), 'tasks', sum(len(v['test']) for v in challenges.values()), 'outputs; clock',
          TOTAL_SECONDS, 's', flush=True)
"""


def src(cell):
    return "".join(cell["source"])


def set_source(cell, text):
    cell["source"] = text.splitlines(keepends=True)
    if cell["cell_type"] == "code":
        cell["outputs"], cell["execution_count"] = [], None


def find(nb, pred):
    hits = [i for i, c in enumerate(nb["cells"]) if pred(src(c))]
    assert len(hits) == 1, hits
    return hits[0]


def timed_settings(text, nvarc):
    for old, new in (("    'visible_max_seconds': 4200,\n", f"    'visible_max_seconds': {float(T)},\n"),
                     ("    'direct_visible_max_tokens': 24576,\n", "    'direct_visible_max_tokens': 65536,\n"),
                     ("    'direct_visible_reasoning_effort': 'low',\n", "    'direct_visible_reasoning_effort': 'xhigh',\n"),
                     ("    'visible_speed_minutes': 5,\n", "    'visible_speed_minutes': 0,\n"),
                     ("    'visible_tail': False,\n", "")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    add = f"    'timed_visible_seconds': {T},\n" + (f"    'timed_nvarc_seconds': {T},\n" if nvarc else "")
    return text.replace("}\nMETA = SETTINGS", add + "}\nMETA = SETTINGS")


def build(base, slug, nvarc):
    nb = copy.deepcopy(json.loads((NB / f"{base}.ipynb").read_text(encoding="utf-8")))
    s = find(nb, lambda t: t.lstrip().startswith("# Edit serving values here"))
    st = timed_settings(src(nb["cells"][s]), nvarc)
    old_id = f"    'run_id': '{base}',\n"
    assert st.count(old_id) == 1
    set_source(nb["cells"][s], st.replace(old_id, f"    'run_id': '{slug}',\n"))
    if nvarc:
        fly = json.loads((NB / f"{FLY}.ipynb").read_text(encoding="utf-8"))
        for pred in (lambda t: t.startswith("%%writefile settings.py"), lambda t: "expected_primary_settings = " in t):
            set_source(nb["cells"][find(nb, pred)], src(fly["cells"][find(fly, pred)]))
        test = copy.deepcopy(fly["cells"][find(fly, lambda t: t.startswith("# TEST build (builder --fnx-timed"))])
    else:
        test = copy.deepcopy(nb["cells"][1])
        set_source(test, FN_TEST_CELL)
    nb["cells"].insert(2, test)
    md = src(nb["cells"][0])
    set_source(nb["cells"][0], f"# TIMED TEST ({T // 3600} h, full public eval) of {base}\n\nNever submit this build.\n\n" + md)
    (NB / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = json.loads((NB / f"{base}.kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(id=meta["id"].split("/", 1)[0] + "/" + slug, title=slug, code_file=f"{slug}.ipynb")
    (NB / f"{slug}.kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", slug, len(nb["cells"]), "cells")


build("arc2026-nvarc38-fnx-r64cv-v030-20261029", "arc2026-fnx-r64cv-nvarc-a6-timed6h-20261029", True)
build("arc2026-fnx-only-r64cvx2-v030-20261029", "arc2026-fnx-only-r64cvx2-timed6h-20261029", False)
