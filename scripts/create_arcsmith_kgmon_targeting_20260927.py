#!/usr/bin/env python3
"""Build a local KGMon-routing candidate from the immutable, scored v13 source."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import tokenize

from repair_arcsmith_nvarc_runtime_20260925 import (
    code,
    function,
    put,
    replace_assignment,
    replace_function,
    source,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'work/arcsmith_score625_audit_20260925/inference_repl_repair_20260926/uploaded_source.ipynb'
BASE_SHA = 'f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e'
OUTPUT = ROOT / 'notebooks/arc2026-nvarc-arcsmith-kgmon25-20260927.ipynb'
HELPER = 'scripts/arcsmith_kgmon_admission_20260927.py'
MERGE_FUNCTIONS = (
    '_row_replaceable', '_finite_kgmon_score', '_replacement_record_is_verified', '_replacement_candidate',
    'validate_slot_report', '_retained_slot_payload', 'summarize_slot_report',
    'build_opencode_jobs', 'merge_nvarc_with_opencode',
)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one source anchor: {old[:100]!r}')
    return text.replace(old, new, 1)


def assignment(text, name):
    return next(ast.literal_eval(n.value) for n in ast.parse(text).body
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def repair_kgmon_handoff_guard(nb):
    """Accept selected retained pairs at the strict pre-server handoff gate."""
    cell = next(c for c in nb['cells']
                if 'Strict NVARC handoff validated:' in source(c)
                and not source(c).startswith('%%writefile '))
    text = source(cell)
    text = replace_once(text, '    expected_job_ids = set()',
                        '    from src.modules.nvarc_opencode_ensemble import validate_slot_report\n'
                        '    validate_slot_report(slots, challenges, baseline_submission=nvarc)\n'
                        '    expected_job_ids = set()')
    text = replace_once(text, '        task_has_hole = False',
                        '        task_is_admitted = False')
    text = replace_once(text, '            task_has_hole = task_has_hole or bool(empty)',
                        '            task_is_admitted = task_is_admitted or bool(\n'
                        '                empty or row.get("replaceable") or row.get("replaceable_slots")\n'
                        '            )')
    text = replace_once(text, '        if task_has_hole:', '        if task_is_admitted:')
    text = replace_once(text, 'OpenCode jobs do not exactly match tasks with NVARC holes',
                        'OpenCode jobs do not exactly match KGMon-selected or missing-answer tasks')
    put(cell, text)
    return nb


def reduce_source_indentation(text):
    """Save upload bytes without altering any AST node or string literal."""
    protected_lines = set()
    fstrings = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.STRING:
            protected_lines.update(range(token.start[0] + 1, token.end[0] + 1))
        elif token.type == getattr(tokenize, 'FSTRING_START', -1):
            fstrings.append(token.start[0])
        elif token.type == getattr(tokenize, 'FSTRING_END', -1):
            protected_lines.update(range(fstrings.pop() + 1, token.end[0] + 1))
    lines = []
    for index, line in enumerate(text.splitlines(keepends=True), 1):
        indent = len(line) - len(line.lstrip(' '))
        lines.append(line if index in protected_lines else ' ' * (indent // 2) + line[indent:])
    compact = ''.join(lines)
    if ast.dump(ast.parse(text)) != ast.dump(ast.parse(compact)):
        raise ValueError('Source formatting changed the parsed code')
    return compact


def add_dispatch_barrier(text):
    """Drain selected tasks before permitting any missing-only task to start."""
    helper = '''def job_dispatch_phases(jobs, policy):
    import math

    if policy != "kgmon":
        return [("all_tasks", list(jobs))]
    def has_finite_score(job):
        score = job.get("kgmon_score")
        return type(score) in (int, float) and math.isfinite(score)
    selected = [job for job in jobs if has_finite_score(job)]
    missing = [job for job in jobs if not has_finite_score(job)]
    return [(name, phase) for name, phase in (
        ("selected_kgmon", selected), ("missing_answers", missing),
    ) if phase]


'''
    text = replace_once(text, 'def parse_args() -> argparse.Namespace:',
                        helper + 'def parse_args() -> argparse.Namespace:')
    # The selected recipe uses this task executor. Reject alternate dispatch
    # modes rather than silently losing the phase barrier after a settings edit.
    text = replace_once(text, '    jobs = order_jobs(jobs, challenges, policy=args.job_order, '
                        'explicit_task_ids=explicit_task_ids)', '''    if args.job_order == "kgmon" and (
        args.airv_mode != "single" or args.shared_slot_pool is not None
    ):
        raise SystemExit("KGMon phase barrier requires single mode without a shared slot pool")
    jobs = order_jobs(jobs, challenges, policy=args.job_order, explicit_task_ids=explicit_task_ids)''')
    text = replace_once(text, '            "job_order": getattr(args, "job_order", "challenge"),',
                        '            "job_order": getattr(args, "job_order", "challenge"),\n'
                        '            **({"kgmon_dispatch_policy": "drain-selected-before-missing-v1"}\n'
                        '               if getattr(args, "job_order", "challenge") == "kgmon" else {}),')
    start = text.index('        pending_jobs = iter(jobs)')
    end = text.index('\n    metadata["finished_unix"]', start)
    block = text[start:end]
    block = replace_once(block, 'pending_jobs = iter(jobs)', 'pending_jobs = iter(phase_jobs)')
    block = replace_once(block, '                active[executor.submit(_evaluate_job,',
                         '                phase_receipt["dispatched_task_ids"].append(str(job["task_id"]))\n'
                         '                active[executor.submit(_evaluate_job,')
    block = replace_once(block, '                    job, endpoint = active.pop(future)',
                         '                    job, endpoint = active.pop(future)\n'
                         '                    phase_receipt["completed_task_ids"].append(str(job["task_id"]))')
    block = replace_once(block, '                    active[\n                        executor.submit(',
                         '                    phase_receipt["dispatched_task_ids"].append(str(next_job["task_id"]))\n'
                         '                    active[\n                        executor.submit(')
    phase_start = '''        metadata["job_dispatch_phases"] = []
        for phase_name, phase_jobs in job_dispatch_phases(jobs, args.job_order):
            if time.time() >= stop_at:
                break
            phase_receipt = {
                "phase": phase_name,
                "planned_task_ids": [str(job["task_id"]) for job in phase_jobs],
                "dispatched_task_ids": [], "completed_task_ids": [],
                "started_unix": time.time(), "exhausted": False,
            }
            metadata["job_dispatch_phases"].append(phase_receipt)
'''
    phase_end = '''
            # The executor has joined every in-flight task in this phase.
            # Spare workers must never start a missing-only task early.
            phase_receipt["finished_unix"] = time.time()
            phase_receipt["exhausted"] = (
                len(phase_receipt["completed_task_ids"]) == len(phase_jobs)
            )
            merge_stats = publish_progress(
                records=records, nvarc_submission=nvarc_submission,
                challenges=challenges, slot_report=slot_report,
                output_path=args.output, records_path=records_path, metadata=metadata,
                require_clean_protocol=not args.allow_unclean_protocol,
            )
            if not phase_receipt["exhausted"]:
                break
'''
    return text[:start] + phase_start + ''.join('    ' + line if line.strip() else line
                                               for line in block.splitlines(keepends=True)) + phase_end + text[end:]


def build(merge_functions=MERGE_FUNCTIONS):
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError('Immutable v13 source changed')
    nb = repair_kgmon_handoff_guard(copy.deepcopy(json.loads(raw)))
    settings_cell = next(c for c in nb['cells'] if source(c).startswith('# Edit these values'))
    settings = assignment(source(settings_cell), 'SETTINGS')
    settings['kgmon_target_fraction'] = 0.25
    settings['arcsmith_job_order'] = 'kgmon'
    put(settings_cell, replace_assignment(source(settings_cell), 'SETTINGS', settings))

    module_cell = next(c for c in nb['cells'] if source(c).startswith('%%writefile ')
                       and source(c).splitlines()[0].endswith('/src/modules/nvarc_opencode_ensemble.py'))
    header, original = source(module_cell).split('\n', 1)
    current = (ROOT / 'src/modules/nvarc_opencode_ensemble.py').read_text()
    existing = {n.name for n in ast.parse(original).body if isinstance(n, ast.FunctionDef)}
    for name in merge_functions:
        replacement = function(current, name)
        original = (replace_function(original, name, replacement) if name in existing
                    else original + '\n\n' + replacement + '\n')
    # New admission validation uses the standard-library finite-number check.
    if 'import math\n' not in original:
        original = replace_once(original, 'import json\n', 'import json\nimport math\n')
    compile(original, 'nvarc_opencode_ensemble.py', 'exec')
    put(module_cell, header + '\n' + original)

    helper_cell = code('%%writefile /kaggle/working/arcsmith_inline/bundle/' + HELPER + '\n'
                       + (ROOT / HELPER).read_text())
    # Match the already established inline bundle root, never assume a new one.
    bundle_prefix = header.split('/src/modules/', 1)[0].removeprefix('%%writefile ')
    put(helper_cell, '%%writefile ' + bundle_prefix + '/' + HELPER + '\n' + (ROOT / HELPER).read_text())
    module_index = nb['cells'].index(module_cell)
    nb['cells'].insert(module_index + 1, helper_cell)

    handoff = next(c for c in nb['cells'] if 'counts = load_nvarc_occurrence_counts(CFG.OUTPUT_DIR)' in source(c)
                   and not source(c).startswith('%%writefile '))
    text = source(handoff)
    text = replace_once(text, '    summary = summarize_slot_report(slots)',
                        '''    # Read the same decoded samples and getter used by the primary selection.
    # No solution file or scored outcome is consulted for admission.
    from arc_decoder import ArcDecoder, getter_kgmon
    from scripts.arcsmith_kgmon_admission_20260927 import prepare_kgmon_admission
    decoder = ArcDecoder(None, n_guesses=CFG.N_GUESSES)
    decoder.load_decoded_results(CFG.OUTPUT_DIR)
    slots, confidence = prepare_kgmon_admission(
        nvarc, challenges, slots, decoder.decoded_results, getter_kgmon,
        fraction=float(SETTINGS["kgmon_target_fraction"]),
    )
    confidence["dispatch_policy"] = "drain-selected-before-missing-v1"
    confidence["mixed_task_policy"] = "selected parent may fill missing siblings with the same shared solver"
    atomic_write_json(working / "nvarc_kgmon_admission.json", confidence)
    summary = summarize_slot_report(slots)''')
    text = text.replace('"preserve-all-valid-nvarc-fill-explicit-holes-only"',
                        '"low-kgmon-attempt2-on-new-verified-answer-plus-holes"')
    text = replace_once(text, '"summary": summary,\n            "fail_safe_merge_stats"',
                        '"summary": summary,\n            "kgmon_admission": confidence,\n'
                        '            "fail_safe_merge_stats"')
    text = text.replace('holes-only routing changed', 'KGMon routing changed')
    put(handoff, text)

    runner_cell = next(c for c in nb['cells'] if source(c).startswith('%%writefile ')
                       and source(c).splitlines()[0].endswith('/scripts/run_nvarc_opencode_fallback.py'))
    header, text = source(runner_cell).split('\n', 1)
    text = replace_once(text, '    if policy == "challenge":', '''    if policy == "kgmon":
        # Selected low-confidence tasks precede the unchanged missing-answer queue.
        # One task stays atomic; its weakest selected test row determines order.
        return sorted(jobs, key=lambda job: (
            job.get("kgmon_score") is None,
            float(job["kgmon_score"]) if job.get("kgmon_score") is not None else 0.0,
            int(job.get("task_order", 0)), str(job["task_id"]),
        ))
    if policy == "challenge":''')
    text = replace_once(text, 'choices=("challenge", "visible-sjf", "explicit"),',
                        'choices=("challenge", "visible-sjf", "explicit", "kgmon"),')
    text = add_dispatch_barrier(text)
    put(runner_cell, header + '\n' + text)

    runtime_cell = next(c for c in nb['cells'] if 'def runner_command(' in source(c)
                        and not source(c).startswith('%%writefile '))
    text = source(runtime_cell)
    text = replace_once(text, '"--board-encoding", "digits", "--concurrency", str(concurrency),',
                        '"--board-encoding", "digits", "--concurrency", str(concurrency),\n'
                        '        "--job-order", SETTINGS["arcsmith_job_order"],')
    text = replace_function(text, '_retained_primary_slots',
                            '''def _retained_primary_slots(primary, candidate, slot_payload):
    from src.modules.nvarc_opencode_ensemble import (
        validate_slot_report, verify_retained_nvarc_slots, merge_nvarc_with_opencode,
    )
    slots = slot_payload.get("slots") if isinstance(slot_payload, dict) else None
    # This check retains every ordinary NVARC slot and every first answer.
    # The merge separately enforces verified, novel output for a replaceable second slot.
    challenge_data = _load_challenges(_competition_file(HIDDEN_RERUN))
    validate_slot_report(slots, challenge_data, baseline_submission=primary)
    proof = verify_retained_nvarc_slots(primary, candidate, challenge_data, slots)
    changed = [(task_id, index, attempt)
               for task_id, rows in slots.items() for index, status in enumerate(rows)
               for attempt in status.get("replaceable", [])
               if candidate[task_id][index][attempt] != primary[task_id][index][attempt]]
    if changed:
        records_path = WORK / "competition" / "records.json"
        records = json.loads(records_path.read_text()).get("records", [])
        authorized, _ = merge_nvarc_with_opencode(primary, records, challenge_data, slots)
        for task_id, index, attempt in changed:
            if candidate[task_id][index][attempt] != authorized[task_id][index][attempt]:
                raise RuntimeError("Second-answer replacement has no matching verified ARCsmith record")
    return proof["retained_nvarc_slots"]''')
    old_start = text.index('        original_hole_order = ')
    old_end = text.index('        ordered_ids = hole_ids +', old_start)
    text = text[:old_start] + '''        # Freeze the same KGMon order used by the worker scheduler.
        by_id = {str(job["task_id"]): job for job in jobs}
        hole_ids = sorted(hole_ids, key=lambda task_id: (
            by_id[task_id].get("kgmon_score") is None,
            float(by_id[task_id]["kgmon_score"]) if by_id[task_id].get("kgmon_score") is not None else 0.0,
            int(by_id[task_id].get("task_order", 0)), task_id,
        ))
''' + text[old_end:]
    text = text.replace('unattempted multi-test tasks first (3+ then 2), then unattempted single-test, '
                        'then attempted holes, preserving stable plan order within each bucket',
                        'lowest-quartile KGMon items first, ascending top-answer score; '
                        'missing-only tasks start only after all selected tasks finish')
    text = text.replace('unattempted-multi-test-count-descending', 'kgmon-drain-selected-before-missing')
    text = text.replace('preserve-all-valid-nvarc-fill-explicit-holes-only',
                        'low-kgmon-attempt2-on-new-verified-answer-plus-holes')
    text = text.replace('no_explicit_nvarc_holes', 'no_admitted_arcsmith_tasks')
    # Put the routing evidence beside the phase logs so the archive carries it.
    text = replace_once(text, '        slot_payload = json.loads(slots_path.read_text())',
                        '        slot_payload = json.loads(slots_path.read_text())\n'
                        '        write_json("KGMON_ADMISSION.json", slot_payload.get("kgmon_admission", {}))')
    put(runtime_cell, text)
    # The public score audit must distinguish authorized slot2 changes from losses.
    acceptance_cell = next(c for c in nb['cells'] if 'def finish_inline_acceptance(' in source(c))
    text = source(acceptance_cell)
    text = replace_once(text, "            for attempt in row.get('kept', []):\n                preserved.append(",
                        "            for attempt in row.get('kept', []):\n"
                        "                if attempt in row.get('replaceable', []):\n"
                        "                    continue\n                preserved.append(")
    text = replace_once(text, "    inference = primary_inference_coverage(info, primary_expected, working)",
                        "    from src.modules.nvarc_opencode_ensemble import merge_nvarc_with_opencode\n"
                        "    expected_merge, merge_proof = merge_nvarc_with_opencode(primary, records, panel, slots)\n"
                        "    inference = primary_inference_coverage(info, primary_expected, working)")
    text = replace_once(text, "        'runner_succeeded': phase.get('returncode') == 0,",
                        "        'runner_succeeded': phase.get('returncode') == 0,\n"
                        "        'kgmon_merge_matches_verified_records': submission == expected_merge,")
    text = replace_once(text, "              'primary_inference': inference,",
                        "              'primary_inference': inference, 'merge_proof': merge_proof,")
    put(acceptance_cell, text)

    # Kaggle limits the serialized notebook to 1 MiB. Keep the entire source
    # readable and inline; compact only indentation in the largest ARCsmith
    # module, leaving its AST, all literal prompts, and NVARC source untouched.
    harness_cell = next(c for c in nb['cells'] if source(c).startswith('%%writefile ')
                        and source(c).splitlines()[0].endswith('/eval_opencode_precommit_reconcile_arc2.py'))
    header, body = source(harness_cell).split('\n', 1)
    put(harness_cell, header + '\n' + reduce_source_indentation(body))

    manifest_cell = next(c for c in nb['cells'] if 'INLINE_SOURCE_SHA256 = ' in source(c))
    manifest = assignment(source(manifest_cell), 'INLINE_SOURCE_SHA256')
    for cell in (module_cell, runner_cell, helper_cell, harness_cell):
        head, body = source(cell).split('\n', 1)
        manifest[head.split('/bundle/', 1)[1]] = hashlib.sha256(body.encode()).hexdigest()
    put(manifest_cell, replace_assignment(source(manifest_cell), 'INLINE_SOURCE_SHA256', manifest))
    nb['metadata']['arc2026_readable_source']['inline_source_files'] = manifest
    nb['metadata']['arcsmith_kgmon_targeting'] = {
        'base_notebook_sha256': BASE_SHA, 'fraction': 0.25,
        'selection_unit': 'test item with two retained answers and finite top-answer KGMon score',
        'merge_policy': 'replace only attempt2 on a verified answer different from both originals',
        'gpu_validated': False, 'uploaded': False,
    }
    put(nb['cells'][0], '''# NVARC + ARCsmith: lowest-quartile KGMon targeting

NVARC runs first with the unchanged submission recipe: 4 training passes x 8
geometry variants = 32 training examples, 16 inference views, 8 rescoring views.
ARCsmith uses 16 concurrent task workers on one four-L4 tensor-parallel server.

After NVARC, rank test items with two retained answers by the KGMon score of their first
answer (lower means weaker). Select the lowest 25%, rounded up, breaking ties
deterministically by task ID and test index. Scores are read only from current
NVARC decoded candidates; unavailable, nonfinite or mismatched scores are
reported and excluded. Items missing either answer stay in the later missing-answer
phase, even if their remaining answer has a low score. No test solutions or
leaderboard outcomes affect routing.

Selected items are processed from lowest score upward. A multi-test task runs
once using one shared solver; only its selected second-answer slots can change.
Missing-only tasks start only after every selected task has finished, and only
if time remains. Free worker slots do not pull missing-only tasks forward while
selected tasks are still running. A selected multi-test task may also fill its
missing sibling outputs with the same solver, without a separate search.

**Keep both original answers until a new answer is returned.** Replace only
attempt 2, only with a valid training-verified ARCsmith result different from
both original answers. A duplicate, failed solver, timeout or missing result
leaves the original pair unchanged. Attempt 1 is always preserved. Ordinary
missing-answer slots retain the existing hole-filling behavior.

The notebook records scores, selection, replacement decisions and preserved
slots. Public validation retains the four-task/five-output reduced 8/2/2 panel;
hidden reruns use the full challenge set and unchanged 32/16/8 settings.
This candidate is based on scored v13 (29.44); its changed routing has CPU
regression coverage but has not yet been run on Kaggle or submitted.
''')
    for cell in nb['cells']:
        cell.pop('id', None)
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
            value = source(cell)
            if value.startswith('%%writefile ') and not value.splitlines()[0].endswith('.py'):
                continue
            compile(value.split('\n', 1)[1] if value.startswith('%%writefile ') else value,
                    '<candidate-cell>', 'exec')
    upload_payload = copy.deepcopy(nb)
    for cell in upload_payload['cells']:
        cell['source'] = source(cell)
    if len(json.dumps(upload_payload).encode()) >= 1024 * 1024:
        raise ValueError('Kaggle quick-save payload exceeds the 1 MiB source limit')
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--merge-functions', nargs='+', default=MERGE_FUNCTIONS)
    args = parser.parse_args()
    nb = build(args.merge_functions)
    args.output.write_text(json.dumps(nb, indent=1) + '\n')
    print(args.output)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
