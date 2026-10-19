#!/usr/bin/env python3
"""Prepare a local, unsubmitted primary/fill notebook with audit fixes.

Keep the LR, augmentation counts, ordering and fallback budget policy unchanged.
This builder does not upload or launch a Kaggle run.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

import create_nvarc93k_dual_lr_ensemble_20260919 as base
import create_nvarc93k_nvfp4_multitest_first_notebook as attention_source

OUTPUT = base.ROOT / "notebooks/nvarc93k-primary-fill-audit-fixes-20260922.ipynb"


def replace(source: str, old: str, new: str) -> str:
    return base._replace_once(source, old, new, "primary/fill audit repair")


def repair_attention_fallback(source: str) -> str:
    """Reuse the ensemble's tested FlashAttention-compatible mask implementation."""
    fixed = next(
        node for node in ast.walk(ast.parse(attention_source.UNSLOTH_COMPAT_SHIM))
        if isinstance(node, ast.FunctionDef) and node.name == "_fallback_flash_attn_func"
    )
    replacement = ast.unparse(fixed)
    replacement = replace(replacement,
        "    left, right = window_size if window_size is not None else (-1, -1)",
        """    # Preserve this Qwen runner's existing square self-attention convention.
    # Its cached single-token caller omits causal, and must still see all keys.
    causal = bool(causal) or (q_len == kv_len and q_len > 1)
    left, right = window_size if window_size is not None else (-1, -1)""")
    original = next(
        node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_fallback_flash_attn_func"
    )
    return replace(source, ast.get_source_segment(source, original), replacement)


def build_notebook() -> dict:
    previous = base.PRIMARY_THEN_FILL
    try:
        base.PRIMARY_THEN_FILL = True
        notebook = copy.deepcopy(base.build_notebook())
    finally:
        base.PRIMARY_THEN_FILL = previous
    cells = {}
    for cell in notebook["cells"]:
        source = base._text(cell)
        if source.startswith("%%writefile "):
            name = source.splitlines()[0].split()[1]
            cells[name] = cell

    def get(name):
        return base._text(cells[name]).split("\n", 1)[1]

    def put(name, text):
        compile(text, name, "exec")
        base._set_text(cells[name], f"%%writefile {name}\n" + text)

    # Include setup time in the short public smoke, without changing hidden runs.
    first_code_index = next(i for i, c in enumerate(notebook["cells"]) if c.get("cell_type") == "code")
    clock_cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": []}
    base._set_text(clock_cell, '''import os as _public_os
import time as _public_time
_public_os.environ["NVARC_PUBLIC_START_UNIX"] = str(_public_time.time())
''')
    notebook["cells"].insert(first_code_index, clock_cell)
    settings = get("settings.py")
    settings = replace(settings, "TOTAL_RUN_SECONDS = 12 * 3600\n", """TOTAL_RUN_SECONDS = 12 * 3600
PUBLIC_RUN_SECONDS = 30 * 60
PUBLIC_FINALIZE_SECONDS = 2 * 60
""")
    settings = replace(settings, """def compute_end_time() -> float:
    return time.time() + TOTAL_RUN_SECONDS - TIMEOUT_SAFETY_SECONDS
""", """def compute_end_time() -> float:
    if is_rerun():
        return time.time() + TOTAL_RUN_SECONDS - TIMEOUT_SAFETY_SECONDS
    started = float(os.environ.get("NVARC_PUBLIC_START_UNIX", time.time()))
    return started + PUBLIC_RUN_SECONDS - PUBLIC_FINALIZE_SECONDS
""")
    put("settings.py", settings)

    decoder = get("arc_decoder.py")
    decoder = replace(
        decoder,
        'filename.endswith(".tmp") or filename.endswith(".lock")',
        'filename.endswith((".tmp", ".lock")) or ".tmp." in filename',
    )
    decoder = replace(decoder,
        '            self.decoded_results[base_key] = self.decoded_results.get(base_key, {})\n',
        '',
    )
    decoder = replace(decoder,
        '                if isinstance(sample, dict) and "solution" in sample:\n',
        '''                if isinstance(sample, dict) and "solution" in sample:
                    try:
                        grid = np.asarray(sample["solution"])
                        valid = (grid.ndim == 2 and all(0 < side <= 30 for side in grid.shape)
                                 and np.issubdtype(grid.dtype, np.integer)
                                 and np.all((grid >= 0) & (grid <= 9)))
                    except (TypeError, ValueError):
                        valid = False
                    if not valid:
                        continue
                    self.decoded_results.setdefault(base_key, {})
''')
    put("arc_decoder.py", decoder)

    starter = get("starter.py")
    old_start = starter.index('    def attempted_base_keys(arm):')
    old_end = starter.index('    # Coverage first:', old_start)
    starter = starter[:old_start] + '''    def attempted_base_keys(arm):
        # Use the same committed, readable, nonempty candidates as the merger.
        from arc_decoder import ArcDecoder
        decoder = ArcDecoder(None, n_guesses=2)
        decoder.load_decoded_results(str(Path(CFG.OUTPUT_DIR) / arm))
        return {key for key, samples in decoder.decoded_results.items() if samples}

''' + starter[old_end:]
    put("starter.py", starter)

    solver = repair_attention_fallback(get("arc_solver.py"))
    solver = replace(solver,
        '    group_limit = CFG.group_timeout_seconds(len(group_keys))\n',
        '''    group_limit = CFG.group_timeout_seconds(len(group_keys))
    group_end_time = min(end_time, group_start + group_limit) if group_limit is not None else end_time
''')
    solver = replace(solver,
        '''        if time.time() >= end_time:
            return True
        return group_limit is not None and (time.time() - group_start) > group_limit
''',
        '        return time.time() >= group_end_time\n')
    solver = replace(solver, 'callbacks=[TimeoutCallback(end_time)],', 'callbacks=[TimeoutCallback(group_end_time)],')
    solver = replace(solver,
        '            model.train()\n            stats = trainer.train()\n',
        '''            # Keep only scalar diagnostics, not GPU tensors throughout the task.
            del probe_outputs, probe_inputs, probe_loss, probe_batch, probe_labels
            model.train()
            stats = trainer.train()
''')
    solver = replace(solver,
        'dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)',
        'dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, group_end_time)')
    solver = replace(solver,
        'def calc_scores_batched(queries, answers, tokenizer, model, batch_size: int):',
        'def calc_scores_batched(queries, answers, tokenizer, model, batch_size: int, end_time=None):')
    solver = replace(solver,
        '    for start in range(0, len(queries), max(1, int(batch_size))):\n',
        '''    for start in range(0, len(queries), max(1, int(batch_size))):
        if end_time is not None and time.time() >= end_time:
            break
''')
    solver = replace(solver,
        'def compute_model_aug_scores(bk, solution, puzzle_ds_multi, formatter, tokenizer, model, max_seq_length, max_new_tokens):',
        'def compute_model_aug_scores(bk, solution, puzzle_ds_multi, formatter, tokenizer, model, max_seq_length, max_new_tokens, end_time=None):')
    solver = replace(solver,
        'return calc_scores_batched(aug_queries, aug_answers, tokenizer, model, CFG.RESCORE_BATCH_SIZE)',
        'return calc_scores_batched(aug_queries, aug_answers, tokenizer, model, CFG.RESCORE_BATCH_SIZE, end_time=end_time)')
    start = solver.index('                for subkey_id, scored_beams in dfs_result:')
    end = solver.index('\n        flush_decoded(', start)
    solver = solver[:start] + '''                pending_scores = {}
                for subkey_id, scored_beams in dfs_result:
                    subkey = subkeys[subkey_id]
                    bk = subkey.split(".")[0]
                    for beam_score, beam_tokens in scored_beams:
                        array = formatter.convert_tokens_to_array(beam_tokens)
                        if array is None:
                            continue
                        solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)
                        grid_id = (bk, tuple(map(tuple, solution)))
                        inference_score_bank[grid_id].append(float(beam_score))
                        decoded_by_subkey[subkey].append({
                            "beam_score": float(beam_score), "solution": solution, "_grid_id": grid_id,
                        })
                        if (str(CFG.KGMON_RESCORING_MODE).lower() in {"rescore", "both"}
                                and grid_id not in model_scores_cache):
                            pending_scores[grid_id] = (bk, solution, subkey)

                # Save every grid in this decoded batch before optional rescoring.
                flush_decoded(decoded_by_subkey, model_scores_cache, inference_score_bank, rank)
                for grid_id, (bk, solution, subkey) in pending_scores.items():
                    if group_timed_out():
                        break
                    try:
                        print(f"[Rank {rank}] scoring {subkey}")
                        model_scores_cache[grid_id] = compute_model_aug_scores(
                            bk=bk, solution=solution, puzzle_ds_multi=puzzle_ds_multi,
                            formatter=formatter, tokenizer=tokenizer, model=model,
                            max_seq_length=CFG.MAX_SEQ_LENGTH, max_new_tokens=max_new_tokens,
                            end_time=group_end_time,
                        )
                    except Exception as exc:
                        # Beam scores remain usable when a rescore fails.
                        model_scores_cache[grid_id] = []
                        print(f"[Rank {rank}] rescore failed for {subkey}; saved candidates retained: {exc}")
                        traceback.print_exc()
                flush_decoded(decoded_by_subkey, model_scores_cache, inference_score_bank, rank)
''' + solver[end:]
    put("arc_solver.py", solver)

    merger = get("make_submission.py")
    merger = replace(merger,
        '    selected = decoder.run_selection_algo(CFG.SELECTION_ALGORITHM)\n',
        '''    expected_keys = set(decoder.dataset.keys)
    selected = {key: grids for key, grids in decoder.run_selection_algo(CFG.SELECTION_ALGORITHM).items()
                if grids and key in expected_keys}
''')
    merger = replace(merger,
        '            "task_count": len(submission),\n',
        '''            "candidate_output_count": len(low_keys | high_keys),
            "primary_output_count": len(high_keys),
            "fallback_output_count": len(low_keys - high_keys),
            "placeholder_output_count": sum(len(rows) for rows in submission.values()) - len(low_keys | high_keys),
            "task_count": len(submission),
''')
    merger = replace(merger,
        '''        print("*** Dual-LR submission generation failed; writing minimal fallback.")
        traceback.print_exc()
        data = ArcDataset.from_file(CFG.challenges_path())
        with open(CFG.SUBMISSION_PATH, "w") as handle:
            json.dump(data.get_submission({}), handle)
''',
        '''        traceback.print_exc()
        if os.path.isfile(CFG.SUBMISSION_PATH):
            print("*** Merge failed; retaining the previously published submission.")
        else:
            data = ArcDataset.from_file(CFG.challenges_path())
            tmp_path = f"{CFG.SUBMISSION_PATH}.tmp"
            with open(tmp_path, "w") as handle:
                json.dump(data.get_submission({}), handle)
            os.replace(tmp_path, CFG.SUBMISSION_PATH)
        raise
''')
    put("make_submission.py", merger)
    run_all = get("run_all.py")
    run_all = replace(run_all,
        'name.startswith(".") or name.endswith((".tmp", ".lock"))',
        'name.startswith(".") or name.endswith((".tmp", ".lock")) or ".tmp." in name')
    put("run_all.py", run_all)

    for cell in notebook["cells"]:
        text = base._text(cell)
        if 'primary_outputs = int(receipt.get(' in text:
            text = replace(text,
                '''primary_outputs = int(receipt.get("lr5e5_decoded_outputs", 0))
if primary_outputs < expected_visible_outputs:
    raise RuntimeError(
        f"lr5e5 decoded only {primary_outputs}/{expected_visible_outputs} required outputs"
    )''',
                '''candidate_outputs = int(receipt.get("candidate_output_count", 0))
if candidate_outputs < expected_visible_outputs:
    raise RuntimeError(
        f"primary/fill decoded only {candidate_outputs}/{expected_visible_outputs} required outputs"
    )''')
            text = text.replace('Validated complete submission artifact:', 'Validated submission structure; candidate coverage is recorded separately:')
            base._set_text(cell, text)
    base._set_text(notebook["cells"][0], base._text(notebook["cells"][0]) + '''

Audit fixes (CPU regression checks passed; Kaggle GPU validation pending): discard temporary/empty/invalid
candidate artifacts; preserve decoded grids before rescoring; retain the last
submission if merging fails; propagate the 22-minute task deadline into training,
decoding and rescoring at their next check; report real candidate coverage.
LRs, 32 training examples, 16 inference augmentations, 8 rescoring augmentations,
shortest-first ordering and the optional post-primary fill policy are unchanged.
The fill phase still depends on time left after the primary queue completes.
The attention fallback now uses the ensemble audit's corrected cached/chunked
causal masks and sliding windows, while preserving square Qwen self-attention.

Public validation is restricted to four tasks (five test outputs), with a
30-minute budget measured from the first code cell and two minutes reserved
for finalization. Hidden competition reruns retain the full task set and the
12-hour budget with the existing 10-minute finalization reserve.
''')
    notebook["metadata"]["arc2026_audit"] = {
        "date": "2026-09-22", "status": "cpu_validated_gpu_acceptance_pending",
        "reference_submission": 56447046, "reference_score": 27.22,
        "policy_parameters_changed": False,
        "attention_fallback": "ensemble lower-right/window repair; legacy square Qwen convention retained",
    }
    return notebook


def main():
    notebook = build_notebook()
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        text = base._text(cell)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        compile(text, "notebook-cell", "exec")
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    print(json.dumps({"output": str(OUTPUT), "sha256": hashlib.sha256(payload.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
