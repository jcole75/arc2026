#!/usr/bin/env python3
"""Create a derived NVARC notebook with training/decode/rescore timing.

This tool only reads the source notebook and writes a derived notebook plus a
manifest. It never imports the extracted solver, opens solutions, starts a
GPU process, or edits the source notebook.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any


SCRIPT_VERSION = "nvarc-stage-timing-v2"
DEFAULT_NOTEBOOK = Path(
    "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timing_patch(source: str) -> str:
    """Patch only the extracted ``arc_solver.py`` cell in a notebook."""
    required = (
        "def safe_write_pickle_bz2(path: str, obj) -> None:",
        "def process_group(rank, group_keys, arc_test_set, model, tokenizer, default_weights, collator, formatter, max_new_tokens, max_score, end_time):",
        "stats = trainer.train()",
        "dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)",
        "model_scores_cache[grid_id] = compute_model_aug_scores(",
        "finally:\n        # A final flush is cheap and protects partial work if the group exits early.",
    )
    missing = [marker for marker in required if marker not in source]
    if missing:
        raise ValueError(f"source does not match expected notebook contract: {missing}")
    if "stage_timing" in source:
        raise ValueError("source already contains stage_timing; refusing double instrumentation")

    source = source.replace(
        "import io\nimport os\n",
        "import io\nimport json\nimport os\n",
        1,
    )
    helper = '''


def _write_stage_timing(path: str, payload: dict[str, Any]) -> None:
    """Atomically persist timing metadata; never includes grids or solutions."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
'''
    source = source.replace(
        "    os.replace(tmp, path)\n\n\ndef clone_state_dict",
        "    os.replace(tmp, path)\n" + helper + "\n\ndef clone_state_dict",
        1,
    )
    source = source.replace(
        "    group_start = time.time()\n    group_limit = CFG.group_timeout_seconds(len(group_keys))\n",
        '''    group_start = time.time()
    group_start_monotonic = time.perf_counter()
    stage_timing = {
        "schema": "nvarc-stage-timing-v1",
        "group_label": group_label,
        "group_keys": group_keys,
        "rank": int(rank),
        "pid": int(os.getpid()),
        "group_started_unix": group_start,
        "ttt_seconds": None,
        "trainer_train_runtime_seconds": None,
        "decode_seconds": 0.0,
        "decode_batch_count": 0,
        "rescore_seconds": 0.0,
        "rescore_call_count": 0,
        "timed_out": False,
        "status": "started",
    }
    group_completed = False
    group_limit = CFG.group_timeout_seconds(len(group_keys))
''',
        1,
    )
    source = source.replace(
        '''    def group_timed_out():
        if time.time() >= end_time:
            return True
        return group_limit is not None and (time.time() - group_start) > group_limit
''',
        '''    def group_timed_out():
        timed_out = time.time() >= end_time or (
            group_limit is not None and (time.time() - group_start) > group_limit
        )
        if timed_out:
            stage_timing["timed_out"] = True
        return timed_out
''',
        1,
    )
    source = source.replace(
        "            stats = trainer.train()\n            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)\n",
        '''            ttt_started = time.perf_counter()
            stats = trainer.train()
            stage_timing["ttt_seconds"] = time.perf_counter() - ttt_started
            train_metrics = getattr(stats, "metrics", None) or {}
            if isinstance(train_metrics, dict):
                raw_train_runtime = train_metrics.get("train_runtime")
                if raw_train_runtime is not None:
                    stage_timing["trainer_train_runtime_seconds"] = float(raw_train_runtime)
            model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
''',
        1,
    )
    source = source.replace(
        "                dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)\n\n                for subkey_id, scored_beams in dfs_result:\n",
        '''                decode_started = time.perf_counter()
                dfs_result = inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time)
                stage_timing["decode_seconds"] += time.perf_counter() - decode_started
                stage_timing["decode_batch_count"] += 1

                for subkey_id, scored_beams in dfs_result:
''',
        1,
    )
    source = source.replace(
        "                            model_scores_cache[grid_id] = compute_model_aug_scores(\n",
        '''                            rescore_started = time.perf_counter()
                            model_scores_cache[grid_id] = compute_model_aug_scores(
''',
        1,
    )
    source = source.replace(
        "                                max_new_tokens=max_new_tokens,\n                            )\n\n                        decoded_by_subkey[subkey].append({\n",
        '''                                max_new_tokens=max_new_tokens,
                            )
                            stage_timing["rescore_seconds"] += time.perf_counter() - rescore_started
                            stage_timing["rescore_call_count"] += 1

                        decoded_by_subkey[subkey].append({
''',
        1,
    )
    source = source.replace(
        '        print(f"[Rank {rank}] finished group [{group_label}] in {spend_time:.1f}s")\n\n    finally:\n',
        '        print(f"[Rank {rank}] finished group [{group_label}] in {spend_time:.1f}s")\n        group_completed = not group_timed_out()\n\n    finally:\n',
        1,
    )
    source = source.replace(
        '''    finally:
        # A final flush is cheap and protects partial work if the group exits early.
        try:
''',
        '''    finally:
        stage_timing["group_finished_unix"] = time.time()
        stage_timing["group_elapsed_seconds"] = time.perf_counter() - group_start_monotonic
        stage_timing["status"] = "completed" if group_completed else "partial"
        timing_name = (
            f"timing_{stable_seed(group_label)}_{os.getpid()}_"
            f"{int(group_start * 1_000_000)}.json"
        )
        try:
            _write_stage_timing(os.path.join(CFG.OUTPUT_DIR, timing_name), stage_timing)
        except Exception:
            traceback.print_exc()
        # A final flush is cheap and protects partial work if the group exits early.
        try:
''',
        1,
    )
    return source


def instrument_notebook(input_path: Path, output_path: Path, manifest_path: Path) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    notebook = json.loads(input_path.read_text(encoding="utf-8"))
    matches = []
    for index, cell in enumerate(notebook.get("cells", [])):
        source = "".join(cell.get("source", []))
        if source.startswith("%%writefile arc_solver.py"):
            matches.append((index, source))
    if len(matches) != 1:
        raise ValueError(f"expected one arc_solver cell, found {len(matches)}")
    cell_index, source = matches[0]
    patched = _timing_patch(source)
    notebook["cells"][cell_index]["source"] = patched.splitlines(keepends=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    manifest = {
        "schema": SCRIPT_VERSION,
        "created_unix": time.time(),
        "input_notebook": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "derived_notebook": str(output_path.resolve()),
        "derived_sha256": sha256_file(output_path),
        "instrumented_cell_index": cell_index,
        "stages": ["ttt", "decode", "rescore"],
        "timing_outputs": "timing_<stable_group_seed>_<pid>_<group_start_us>.json",
        "label_safety": {
            "solutions_opened_by_instrumentation": False,
            "query_outputs_added": False,
            "instrumentation_only": True,
        },
        "execution": {"gpu_launched": False, "model_loaded": False},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = instrument_notebook(args.input, args.output, args.manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
