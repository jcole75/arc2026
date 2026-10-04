#!/usr/bin/env python3
"""Build the direct-prompt fallback candidate from the immutable, scored v13 source.

v13 (`nvarc-arcsmith-l4x4-lower-quartile-kgmon` version 13, public 29.44) runs NVARC, then fills the slots
NVARC left empty with the ARCsmith agent in the residual time. This candidate keeps NVARC, the handoff
(slot report + fallback plan) and every integrity check byte-identical, and replaces the agent phase with a
direct-prompt phase: ARC Prize's model_baseline prompt, one chat request per empty (task, test index),
reasoning_effort xhigh, a high max_tokens, answers banked into the root submission as they arrive and only
into attempt slots the plan marks empty. Evidence: docs/experiments/arcsmith_prefix_cache_audit_20261001.md
(arm H: 9/50 on holdout30 at a 64k cap; ARC Prize table: 10/30 tasks at ~80k thinking tokens).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from repair_arcsmith_nvarc_runtime_20260925 import code, put, replace_assignment, source

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "work/arcsmith_score625_audit_20260925/inference_repl_repair_20260926/uploaded_source.ipynb"
BASE_SHA = "f45e8623fa97befe78790b3cb4f9e5d555372972079b99013a75f00364e2d94e"
BUNDLED = {"scripts/direct_arm.py": ROOT / "scripts/direct_arm.py",
           "scripts/arcprize_system_prompt.txt": ROOT / "scripts/arcprize_system_prompt.txt"}
OUTPUT = ROOT / "notebooks/arc2026-nvarc-direct-fallback-20261002.ipynb"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one source anchor: {old[:100]!r}")
    return text.replace(old, new, 1)


def assignment_literal(text, name):
    import ast
    return next(ast.literal_eval(n.value) for n in ast.parse(text).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


DIRECT_PHASE = '''
def _direct_targets(jobs, hole_ids):
    """Empty (task, test index) pairs in the handoff plan, in the audited task order."""
    order = {task_id: index for index, task_id in enumerate(hole_ids)}
    targets = []
    for job in sorted(jobs, key=lambda j: order.get(str(j.get("task_id")), 10**9)):
        for query in job.get("queries") or []:
            empty = [a for a in ("attempt_1", "attempt_2") if a in set(query.get("empty_slots") or [])]
            if empty:
                targets.append({"task_id": str(job["task_id"]), "test_index": int(query["test_index"]),
                                "empty_slots": empty})
    return targets


def _merge_direct(primary, direct, targets, challenges):
    """Fill only plan-empty slots from direct answers; every retained NVARC slot stays byte-identical."""
    merged = json.loads(json.dumps(primary))
    filled = 0
    for target in targets:
        task_id, index = target["task_id"], target["test_index"]
        rows = direct.get(task_id) if isinstance(direct, dict) else None
        if not isinstance(rows, list) or index >= len(rows):
            continue
        grid = rows[index].get("attempt_1")
        if not _valid_grid(grid) or grid == [[0]]:
            continue
        row = merged[task_id][index]
        for attempt in target["empty_slots"]:
            other = "attempt_2" if attempt == "attempt_1" else "attempt_1"
            if row[attempt] == [[0]] and row[other] != grid:
                row[attempt] = grid
                filled += 1
                break
    if not _valid_submission(merged, challenges):
        raise RuntimeError("direct merge produced a non-full-shape submission")
    return merged, filled


def run_direct_phase(panel, primary, jobs, hole_ids, budget, challenges):
    """Direct-prompt fallback on the plan's empty slots; progressive, label-free banking."""
    global RUNNER
    phase_dir = WORK / "direct"
    phase_dir.mkdir(exist_ok=True)
    bundle = Path(STATE["bundle"]["path"])
    targets = _direct_targets(jobs, hole_ids)
    (phase_dir / "targets.json").write_text(json.dumps([[t["task_id"], t["test_index"]] for t in targets]))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    started = now()
    deadline = min(STARTED + MAX_SECONDS - ARCHIVE_RESERVE, started + budget)
    cmd = [
        sys.executable, "-u", str(bundle / "scripts/direct_arm.py"),
        "--challenges", str(panel), "--out", str(phase_dir), "--targets", str(phase_dir / "targets.json"),
        "--base-url", f"http://127.0.0.1:{SERVER_PORT}", "--model", MODEL_ID,
        # Visible runs use low effort so the integration check gets parsed answers in minutes; hidden runs keep xhigh.
        "--effort", str(SETTINGS["direct_reasoning_effort"] if HIDDEN_RERUN else SETTINGS["direct_visible_reasoning_effort"]),
        # Cheap public integration check only; hidden reruns keep the full cap (same pattern as NVARC's PUBLIC_VALIDATION).
        "--max-tokens", str(SETTINGS["direct_max_tokens"] if HIDDEN_RERUN else SETTINGS["direct_visible_max_tokens"]),
        "--attempts", str(SETTINGS["direct_attempts"]), "--concurrency", str(SETTINGS["direct_concurrency"]),
        "--template", str(bundle / "scripts/arcprize_system_prompt.txt"),
        "--deadline-seconds", str(max(1, int(deadline - started - (SETTINGS["direct_launch_reserve_seconds"] if HIDDEN_RERUN else 300)))),
        "--hard-deadline-seconds", str(max(1, int(deadline - started - 60))),
        "--stream-tokens-per-second", str(SETTINGS["direct_stream_tokens_per_second"]),
        "--min-useful-tokens", str(SETTINGS["direct_min_useful_tokens"] if HIDDEN_RERUN else 1024),
    ]
    log = (phase_dir / "direct.log").open("w")
    RUNNER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    phase = {"argv": cmd, "pid": RUNNER.pid, "started_unix": started, "budget_seconds": budget,
             "target_count": len(targets), "policy": "fill-plan-empty-slots-only-from-direct-answers"}
    write_json("DIRECT_STARTING.json", phase)
    last_bank = 0.0
    filled = 0

    def bank():
        direct_path = phase_dir / "submission.json"
        if not direct_path.is_file():
            return 0
        try:
            direct = json.loads(direct_path.read_text())
        except ValueError:
            return 0  # writer mid-flight
        merged, count = _merge_direct(primary, direct, targets, challenges)
        _atomic_submission(merged, challenges)
        return count

    while RUNNER.poll() is None and now() < deadline and not STOP_EVENT.is_set():
        if now() - last_bank >= 60:
            filled = bank()
            emit_runtime_progress("direct", RUNNER, WORK / "vllm_server.log", deadline)
            last_bank = now()
        time.sleep(2)
    if RUNNER.poll() is None:
        terminate_process(RUNNER, grace=10)
        phase["timed_out"] = True
    phase["returncode"] = RUNNER.returncode
    phase["finished_unix"] = now()
    filled = bank()
    records = phase_dir / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()] if records.is_file() else []
    phase.update({
        "requests": len(rows),
        "finished_stop": sum(1 for r in rows if r.get("finish") == "stop"),
        "capped": sum(1 for r in rows if r.get("finish") == "length"),
        "parsed": sum(1 for r in rows if r.get("parsed")),
        "filled_slots": filled,
        "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in rows),
    })
    STATE["phases"]["competition"] = phase
    write_json("DIRECT_FINISHED.json", phase)
    return phase, phase_dir

'''


def build():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Immutable v13 source changed")
    nb = copy.deepcopy(json.loads(raw))

    settings_cell = next(c for c in nb["cells"] if source(c).startswith("# Edit these values"))
    settings = assignment_literal(source(settings_cell), "SETTINGS")
    assert settings["max_num_seqs"] == 16 and settings["kv_cache_bytes"] == 8589934592
    settings.update(
        fallback_stage="direct", kv_cache_dtype="auto", kv_cache_bytes=11811160064, max_num_seqs=8,
        direct_max_tokens=245760, direct_attempts=1, direct_concurrency=8, direct_reasoning_effort="xhigh", direct_visible_reasoning_effort="low",
        direct_launch_reserve_seconds=1500, direct_stream_tokens_per_second=30.0, direct_min_useful_tokens=49152, direct_visible_max_tokens=24576, run_id=settings["run_id"] + "_direct_fallback",
    )
    put(settings_cell, replace_assignment(source(settings_cell), "SETTINGS", settings))

    module_cell = next(c for c in nb["cells"] if source(c).startswith("%%writefile ")
                       and source(c).splitlines()[0].endswith("/scripts/run_nvarc_opencode_fallback.py"))
    bundle_prefix = source(module_cell).splitlines()[0].removeprefix("%%writefile ").rsplit("/scripts/", 1)[0]
    checksum_cell = next(c for c in nb["cells"] if source(c).lstrip().startswith("# Exact checksums"))
    checksums = assignment_literal(source(checksum_cell), "INLINE_SOURCE_SHA256")
    index = nb["cells"].index(module_cell) + 1
    for name, path in BUNDLED.items():
        text = path.read_text()
        # Kaggle's notebook executor normalizes cell text with a trailing newline; a bundled file without
        # one fails the inline checksum (v3 canary: "inline source mismatch: scripts/arcprize_system_prompt.txt").
        if not text.endswith("\n"):
            text += "\n"
        nb["cells"].insert(index, code(f"%%writefile {bundle_prefix}/{name}\n{text}"))
        index += 1
        checksums[name] = hashlib.sha256(text.encode()).hexdigest()
    put(checksum_cell, replace_assignment(source(checksum_cell), "INLINE_SOURCE_SHA256", checksums))

    runtime_cell = next(c for c in nb["cells"] if "def runner_command(" in source(c)
                        and not source(c).startswith("%%writefile "))
    text = source(runtime_cell)
    text = replace_once(text, '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"]),',
                        '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"]),\n'
                        '        "--kv-cache-dtype", SETTINGS["kv_cache_dtype"],')
    text = replace_once(text, "\n\ndef main():\n", DIRECT_PHASE + "\ndef main():\n")
    text = replace_once(
        text,
        '        phase, phase_dir = run_runner(\n'
        '            "competition", ordered_path, primary_path, hole_ids, SETTINGS["concurrency"], budget, challenges\n'
        '        )\n',
        '        if SETTINGS["fallback_stage"] == "direct":\n'
        '            phase, phase_dir = run_direct_phase(ordered_path, primary, jobs, hole_ids, budget, challenges)\n'
        '        else:\n'
        '            phase, phase_dir = run_runner(\n'
        '                "competition", ordered_path, primary_path, hole_ids, SETTINGS["concurrency"], budget, challenges\n'
        '            )\n')
    text = replace_once(text, '            "records": str(phase_dir / "records.json"),\n',
                        '            "records": str(phase_dir / ("records.jsonl" if SETTINGS["fallback_stage"] == "direct" else "records.json")),\n')
    text = replace_once(text, 'STATE["submission_policy"] = "preserve-all-valid-nvarc-fill-explicit-holes-only"',
                        'STATE["submission_policy"] = ("preserve-all-valid-nvarc-fill-explicit-holes-only-direct-prompt"\n'
                        '                                      if SETTINGS["fallback_stage"] == "direct"\n'
                        '                                      else "preserve-all-valid-nvarc-fill-explicit-holes-only")')
    compile(text, "run_cell", "exec")
    put(runtime_cell, text)

    acceptance_cell = next(c for c in nb["cells"] if "def finish_inline_acceptance(" in source(c))
    atext = source(acceptance_cell)
    atext = replace_once(atext, """    verified = [row for row in records if row.get('training_ok_final') is True
                and row.get('source_written') is True]
""", """    verified = [row for row in records if row.get('training_ok_final') is True
                and row.get('source_written') is True]
    direct_records = run_directory / 'direct/records.jsonl'
    direct_mode = direct_records.is_file()
    if direct_mode:
        # Direct-prompt fallback: a "verified solver" row is a parsed direct answer (no code is produced).
        verified = [json.loads(line) for line in direct_records.read_text().splitlines() if line.strip()]
        verified = [row for row in verified if row.get('parsed') is True]
""")
    atext = replace_once(atext, "    report = {'scope': info['scope'], 'checks': checks, 'passed': all(checks.values()),",
                         "    report = {'scope': info['scope'], 'checks': checks, 'passed': all(checks.values()),\n"
                         "              'fallback_mode': 'direct' if direct_mode else 'agent',")
    compile(atext, "acceptance_cell", "exec")
    put(acceptance_cell, atext)
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    args = ap.parse_args()
    nb = build()
    args.output.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "cells": len(nb["cells"])}))


if __name__ == "__main__":
    main()
