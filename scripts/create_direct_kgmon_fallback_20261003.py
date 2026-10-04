#!/usr/bin/env python3
"""Build the direct-prompt + KGMon-targeted fallback candidate from the v18 source.

Base: `notebooks/arc2026-nvarc-arcsmith-scored-holes-validation-20260928.ipynb` (Kaggle
`nvarc-arcsmith-l4x4-lower-quartile-kgmon` v18, public 27.36; self-contained). v18 keeps NVARC as primary,
marks the lowest-KGMon fraction of answered items as `replaceable: ["attempt_2"]`, and fills holes.
This candidate replaces its ARCsmith agent phase with a direct-prompt phase (ARC Prize model_baseline
prompt, xhigh, cap 98,304): every plan-empty slot is filled and every admitted attempt-2 slot is replaced
by the direct answer when it differs from attempt 1; first attempts on all targets precede any second
attempt. Integrity: retained slots stay byte-identical; replaceable changes are authorized against the
direct phase's own records. Evidence: docs/experiments/arcsmith_prefix_cache_audit_20261001.md
(GH200 direct 96k x2: 18/50; NVARC a1 + direct a1 as attempt 2: 16/50 vs NVARC 11/50 on holdout30).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from repair_arcsmith_nvarc_runtime_20260925 import code, put, replace_assignment, source

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-arcsmith-scored-holes-validation-20260928.ipynb"
BASE_SHA = "35dc7c4e793596b3"  # prefix of the sha256 of the v18 source file (checked below)
BUNDLED = {"scripts/direct_arm.py": ROOT / "scripts/direct_arm.py",
           "scripts/arcprize_system_prompt.txt": ROOT / "scripts/arcprize_system_prompt.txt"}
OUTPUT = ROOT / "notebooks/arc2026-nvarc-direct-kgmon-fallback-20261003.ipynb"
MODEL_DATASET = ""  # set via --model-dataset
WHEEL_DATASET = ""  # set via --wheel-dataset: a plain directory of .whl files plus requirements.lock
WHEEL_LOCK_SHA256 = ""  # sha256 of that requirements.lock
SERVER_EXTRA_ARGS = []  # set via --server-extra-arg (repeatable)
PREFIX_CACHING = True  # --no-prefix-caching turns it off (direct prompting has <1% hits; frees state memory)
DROP_IN_DIRECT = [
    "scripts/eval_opencode_precommit_reconcile_arc2.py", "src/modules/opencode_arc_runner.py",
    "scripts/run_nvarc_opencode_fallback.py", "scripts/probe_opencode_proot_native_tools.py",
    "scripts/opencode_shared_slots.py", "scripts/opencode_shared_dispatch.py",
    "src/modules/landlock_rlm_relay_20260908.py", "src/modules/opencode_arc_efficiency.py",
    "scripts/arc_rlm_support.py", "scripts/arc_rlm_visual_context.py", "scripts/render_arc_visual_task.py",
    "scripts/arc_training_repl.py", "scripts/qwen38_compaction_routing.py",
    "scripts/arc_opencode_autonomous_contract.py", "scripts/arc_opencode_compaction_continue.py",
    "scripts/opencode_kaggle_deadline_20260918.py", "scripts/opencode_public2h_lifecycle_verified_20260918.py",
]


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
    """Plan targets in the frozen KGMon order: empty slots to fill, admitted attempt-2 slots to replace."""
    order = {task_id: index for index, task_id in enumerate(hole_ids)}
    targets = []
    for job in sorted(jobs, key=lambda j: order.get(str(j.get("task_id")), 10**9)):
        for query in job.get("queries") or []:
            empty = [a for a in ("attempt_1", "attempt_2") if a in set(query.get("empty_slots") or [])]
            replaceable = [a for a in ("attempt_1", "attempt_2") if a in set(query.get("replaceable_slots") or [])
                           and a not in empty]
            if empty or replaceable:
                targets.append({"task_id": str(job["task_id"]), "test_index": int(query["test_index"]),
                                "empty_slots": empty, "replaceable_slots": replaceable})
    return targets


def _direct_answers(direct_rows, index):
    """Direct answers for one test input, in attempt order, valid grids only."""
    if not isinstance(direct_rows, list) or index >= len(direct_rows):
        return []
    out = []
    for key in ("attempt_1", "attempt_2"):
        grid = direct_rows[index].get(key)
        if _valid_grid(grid) and grid != [[0]] and grid not in out:
            out.append(grid)
    return out


def _merge_direct(primary, direct, targets, challenges):
    """Fill plan-empty slots, replace admitted attempt-2 slots; every other NVARC slot stays identical."""
    merged = json.loads(json.dumps(primary))
    filled = replaced = 0
    for target in targets:
        task_id, index = target["task_id"], target["test_index"]
        answers = _direct_answers(direct.get(task_id) if isinstance(direct, dict) else None, index)
        if not answers:
            continue
        row = merged[task_id][index]
        for attempt in target["empty_slots"]:
            other = "attempt_2" if attempt == "attempt_1" else "attempt_1"
            for grid in answers:
                if row[attempt] == [[0]] and row[other] != grid:
                    row[attempt] = grid
                    filled += 1
                    break
        for attempt in target["replaceable_slots"]:
            other = "attempt_2" if attempt == "attempt_1" else "attempt_1"
            for grid in answers:
                if row[other] != grid and row[attempt] != grid:
                    row[attempt] = grid
                    replaced += 1
                    break
    if not _valid_submission(merged, challenges):
        raise RuntimeError("direct merge produced a non-full-shape submission")
    return merged, filled, replaced


def run_direct_phase(panel, primary, jobs, hole_ids, budget, challenges):
    """Direct-prompt fallback on the plan's targets; progressive, label-free banking."""
    global RUNNER
    phase_dir = WORK / "direct"
    phase_dir.mkdir(exist_ok=True)
    bundle = Path(STATE["bundle"]["path"])
    targets = _direct_targets(jobs, hole_ids)
    (phase_dir / "targets.json").write_text(json.dumps(
        [[t["task_id"], t["test_index"], 0 if t["empty_slots"] else 1] for t in targets]))  # empty slots run first
    (phase_dir / "targets_detail.json").write_text(json.dumps(targets))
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
        # Cheap public integration check only; hidden reruns keep the full cap (NVARC's PUBLIC_VALIDATION pattern).
        "--max-tokens", str(SETTINGS["direct_max_tokens"] if HIDDEN_RERUN else SETTINGS["direct_visible_max_tokens"]),
        "--attempts", str(SETTINGS["direct_attempts"]), "--concurrency", str(SETTINGS["direct_concurrency"]),
        "--template", str(bundle / "scripts/arcprize_system_prompt.txt"),
        "--deadline-seconds", str(max(1, int(deadline - started - (SETTINGS["direct_launch_reserve_seconds"] if HIDDEN_RERUN else 300)))),
        "--hard-deadline-seconds", str(max(1, int(deadline - started - 60))),
        "--stream-tokens-per-second", str(SETTINGS["direct_stream_tokens_per_second"]),
        "--min-useful-tokens", str(SETTINGS["direct_min_useful_tokens"] if HIDDEN_RERUN else 1024),
        # Visible runs disable thinking: at any reasoning effort this model needs >24k tokens per answer, more
        # than the public clock allows, and the integration check needs real parsed answers to exercise the merge.
        *([] if HIDDEN_RERUN else ["--no-think"]),
    ]
    log = (phase_dir / "direct.log").open("w")
    RUNNER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    phase = {"argv": cmd, "pid": RUNNER.pid, "started_unix": started, "budget_seconds": budget,
             "target_count": len(targets), "replaceable_targets": sum(1 for t in targets if t["replaceable_slots"]),
             "policy": "fill-plan-empty-slots-and-replace-admitted-attempt-2-from-direct-answers"}
    write_json("DIRECT_STARTING.json", phase)
    last_bank = 0.0
    filled = replaced = 0

    def bank():
        direct_path = phase_dir / "submission.json"
        if not direct_path.is_file():
            return 0, 0
        try:
            direct = json.loads(direct_path.read_text())
        except ValueError:
            return 0, 0  # writer mid-flight
        merged, f, r = _merge_direct(primary, direct, targets, challenges)
        _atomic_submission(merged, challenges)
        return f, r

    while RUNNER.poll() is None and now() < deadline and not STOP_EVENT.is_set():
        if now() - last_bank >= 60:
            filled, replaced = bank()
            emit_runtime_progress("direct", RUNNER, WORK / "vllm_server.log", deadline)
            last_bank = now()
        time.sleep(2)
    if RUNNER.poll() is None:
        terminate_process(RUNNER, grace=10)
        phase["timed_out"] = True
    phase["returncode"] = RUNNER.returncode
    phase["finished_unix"] = now()
    filled, replaced = bank()
    records = phase_dir / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()] if records.is_file() else []
    phase.update({
        "requests": len(rows),
        "finished_stop": sum(1 for r in rows if r.get("finish") == "stop"),
        "capped": sum(1 for r in rows if r.get("finish") == "length"),
        "parsed": sum(1 for r in rows if r.get("parsed")),
        "filled_slots": filled, "replaced_slots": replaced,
        "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in rows),
    })
    STATE["phases"]["competition"] = phase
    write_json("DIRECT_FINISHED.json", phase)
    return phase, phase_dir

'''

RETAINED_DIRECT = '''    if changed and SETTINGS["fallback_stage"] == "direct":
        # Direct mode: a changed replaceable slot must equal one of the direct phase's recorded answers for
        # that test input and differ from the retained first answer.
        direct_path = WORK / "direct" / "submission.json"
        direct = json.loads(direct_path.read_text()) if direct_path.is_file() else {}
        for task_id, index, attempt in changed:
            answers = _direct_answers(direct.get(task_id), index)
            grid = candidate[task_id][index][attempt]
            if grid not in answers or grid == primary[task_id][index]["attempt_1"]:
                raise RuntimeError("Second-answer replacement has no matching direct record")
        return proof["retained_nvarc_slots"]
'''


PACK_INSTALL_OLD = """    wheel_dataset = find_input(META["wheel_dataset"])
    manifest = first_named(wheel_dataset, "wheelhouse_pack_manifest_v1.json")
    if digest(manifest) != META["wheel_manifest_sha256"]:
        raise RuntimeError("vLLM wheelhouse manifest hash mismatch")
    manifest_data = json.loads(manifest.read_text())
    packs = []
    for name, entry in sorted(manifest_data.get("packs", {}).items()):"""
PACK_INSTALL_NEW = """    wheel_dataset = find_input(META["wheel_dataset"])
    if META.get("wheel_format") == "plain":
        # Plain wheelhouse: every .whl in the dataset, verified by the hash of its requirements.lock.
        manifest = first_named(wheel_dataset, "requirements.lock")
        if digest(manifest) != META["wheel_lock_sha256"]:
            raise RuntimeError("vLLM wheelhouse requirements.lock hash mismatch")
        manifest_data = {"packs": {}}
    else:
        manifest = first_named(wheel_dataset, "wheelhouse_pack_manifest_v1.json")
        if digest(manifest) != META["wheel_manifest_sha256"]:
            raise RuntimeError("vLLM wheelhouse manifest hash mismatch")
        manifest_data = json.loads(manifest.read_text())
    packs = []
    for name, entry in sorted(manifest_data.get("packs", {}).items()):"""
PLAIN_WHEEL_OLD = """    wheel_files = sorted(wheel_dir.glob("*.whl"))"""
PLAIN_WHEEL_NEW = """    wheel_files = sorted(wheel_dir.glob("*.whl"))
    if META.get("wheel_format") == "plain":
        wheel_files = sorted(wheel_dataset.rglob("*.whl"))"""


def build():
    raw = BASE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not digest.startswith(BASE_SHA):
        raise ValueError(f"v18 source changed: {digest}")
    nb = copy.deepcopy(json.loads(raw))

    settings_cell = next(c for c in nb["cells"] if source(c).startswith("# Edit these values"))
    settings = assignment_literal(source(settings_cell), "SETTINGS")
    assert settings["max_num_seqs"] == 16 and settings["kv_cache_bytes"] == 8589934592
    assert settings["arcsmith_job_order"] == "kgmon" and settings["kgmon_target_fraction"] == 0.25
    if MODEL_DATASET:  # the original snapshot dataset vanished from Kaggle on 2026-10-03; v2 is a re-upload of the same files
        settings["model_dataset"] = MODEL_DATASET
    settings.update(wheel_format="pack", server_extra_args=list(SERVER_EXTRA_ARGS), prefix_caching=PREFIX_CACHING)
    if WHEEL_DATASET:  # plain wheelhouse (e.g. vLLM 0.30.0 cu130 py312): verified by its requirements.lock hash
        settings.update(wheel_dataset=WHEEL_DATASET, wheel_format="plain", wheel_lock_sha256=WHEEL_LOCK_SHA256)
    settings.update(
        fallback_stage="direct", kv_cache_dtype="auto", kv_cache_bytes=11811160064, max_num_seqs=32,
        kgmon_target_fraction=1.0, direct_max_tokens=245760, direct_visible_max_tokens=24576,
        # direct_concurrency: per-stream rate was flat from 5 to 8 streams; aggregate scales with streams until the
        # KV pool fills (serving_study_20261004.md).
        direct_attempts=2, direct_concurrency=32, direct_reasoning_effort="xhigh", direct_visible_reasoning_effort="low",
        direct_launch_reserve_seconds=1500, visible_max_seconds=3000, direct_stream_tokens_per_second=30.0, direct_min_useful_tokens=49152, run_id=settings["run_id"] + "_direct_kgmon",
    )
    required = ("direct_reasoning_effort", "direct_visible_reasoning_effort", "direct_max_tokens", "direct_visible_max_tokens",
                "direct_attempts", "direct_concurrency", "direct_launch_reserve_seconds", "direct_stream_tokens_per_second",
                "direct_min_useful_tokens", "kgmon_target_fraction", "fallback_stage")
    missing = [k for k in required if k not in settings]
    if missing:
        raise ValueError(f"SETTINGS missing required direct keys: {missing}")
    put(settings_cell, replace_assignment(source(settings_cell), "SETTINGS", settings))

    module_cell = next(c for c in nb["cells"] if source(c).startswith("%%writefile ")
                       and source(c).splitlines()[0].endswith("/src/modules/nvarc_opencode_ensemble.py"))
    bundle_prefix = source(module_cell).splitlines()[0].removeprefix("%%writefile ").split("/bundle/", 1)[0] + "/bundle"
    checksum_cell = next(c for c in nb["cells"] if source(c).lstrip().startswith("# Exact checksums"))
    checksums = assignment_literal(source(checksum_cell), "INLINE_SOURCE_SHA256")
    index = nb["cells"].index(module_cell) + 1
    for name, path in BUNDLED.items():
        text = path.read_text()
        if not text.endswith("\n"):  # Kaggle's executor newline-terminates cell text; hash what it writes.
            text += "\n"
        nb["cells"].insert(index, code(f"%%writefile {bundle_prefix}/{name}\n{text}"))
        index += 1
        checksums[name] = hashlib.sha256(text.encode()).hexdigest()
    # Agent-only bundle files are not imported on the direct path; dropping them keeps the notebook under
    # Kaggle's 1,000,000-character source limit and makes the open-source form smaller.
    for name in DROP_IN_DIRECT:
        cell = next((c for c in nb["cells"] if source(c).startswith("%%writefile ")
                     and source(c).splitlines()[0].endswith("/" + name)), None)
        if cell is not None:
            nb["cells"].remove(cell)
        checksums.pop(name, None)
    put(checksum_cell, replace_assignment(source(checksum_cell), "INLINE_SOURCE_SHA256", checksums))

    # 2026-10-04: Kaggle now mounts kernel sources at /kaggle/usr/lib/pip-install-unsloth-flash-patch (hyphens)
    # instead of /kaggle/usr/lib/notebooks/sorokin/pip_install_unsloth_flash_patch. The runtime shim matched only
    # the underscore form, so the utility's broken compiled packages shadowed the system ones and NVARC died in 44 s
    # (v7 hidden run "Notebook Threw Exception"). Match either spelling everywhere.
    fixed_hashes = {}
    for fname, pairs in (
        ("runtime_compat.py", [('"pip_install_unsloth_flash_patch" in p]', '"pip_install_unsloth_flash_patch" in p.replace("-", "_")]'),
                               ('"pip_install_unsloth_flash_patch" not in p]', '"pip_install_unsloth_flash_patch" not in p.replace("-", "_")]')]),
        ("starter.py", [('"pip_install_unsloth_flash_patch" in p]', '"pip_install_unsloth_flash_patch" in p.replace("-", "_")]')]),
    ):
        cell = next(c for c in nb["cells"] if source(c).startswith(f"%%writefile {fname}\n"))
        text = source(cell)
        for old_t, new_t in pairs:
            if old_t not in text:
                raise ValueError(f"{fname}: anchor missing {old_t}")
            text = text.replace(old_t, new_t)
        put(cell, text)
        body = text.split("\n", 1)[1]
        written = body if body.endswith("\n") else body + "\n"
        fixed_hashes[fname] = sorted({hashlib.sha256(body.encode()).hexdigest(), hashlib.sha256(written.encode()).hexdigest()})
    check_cell = next(c for c in nb["cells"] if "expected_runtime_hashes = {" in source(c))
    ctext = source(check_cell)
    hashes = assignment_literal(ctext, "expected_runtime_hashes")
    hashes.update(fixed_hashes)
    put(check_cell, replace_assignment(ctext, "expected_runtime_hashes", hashes))

    runtime_cell = next(c for c in nb["cells"] if "def runner_command(" in source(c)
                        and not source(c).startswith("%%writefile "))
    text = source(runtime_cell)
    text = replace_once(text, "'pip_install_unsloth_flash_patch' not in str(m.__file__)",
                        "'pip_install_unsloth_flash_patch' not in str(m.__file__).replace('-', '_')")
    text = replace_once(text, PACK_INSTALL_OLD, PACK_INSTALL_NEW)
    text = replace_once(text, PLAIN_WHEEL_OLD, PLAIN_WHEEL_NEW)
    text = replace_once(text, '"--language-model-only", "--enable-prefix-caching", "--no-enable-log-requests",\n    ]\n',
                        '"--language-model-only", "--no-enable-log-requests",\n'
                        '        ("--enable-prefix-caching" if SETTINGS.get("prefix_caching", True) else "--no-enable-prefix-caching"),\n'
                        '        *SETTINGS.get("server_extra_args", []),\n    ]\n')
    text = replace_once(text, '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"]),',
                        '"--kv-cache-memory-bytes", str(SETTINGS["kv_cache_bytes"]),\n'
                        '        "--kv-cache-dtype", SETTINGS["kv_cache_dtype"],')
    text = replace_once(text, "\n\ndef main():\n", DIRECT_PHASE + "\ndef main():\n")
    text = replace_once(text, '    if changed:\n        records_path = WORK / "competition" / "records.json"\n',
                        RETAINED_DIRECT + '    if changed:\n        records_path = WORK / "competition" / "records.json"\n')
    text = replace_once(text, '        proot_cpu_probe(bundle)\n        proot_bridge_cpu_probe(bundle)\n',
                        '        if SETTINGS["fallback_stage"] != "direct":  # OpenCode sandbox probes; agent-only\n'
                        '            proot_cpu_probe(bundle)\n            proot_bridge_cpu_probe(bundle)\n')
    text = replace_once(text, '        model_admission_request()\n        run_public_routing_canary()\n',
                        '        model_admission_request()\n'
                        '        if SETTINGS["fallback_stage"] != "direct":\n'
                        '            run_public_routing_canary()  # exercises the OpenCode runner; not applicable to the direct phase\n')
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
                         """    if direct_mode:
        replaced = [f'{task_id}_{index}:{attempt}' for task_id, rows in slots.items()
                    for index, row in enumerate(rows) for attempt in row.get('replaceable', [])
                    if submission[task_id][index][attempt] != primary[task_id][index][attempt]]
        checks = {
            'runner_succeeded': phase.get('returncode') == 0,
            'direct_produced_parsed_answer': bool(verified),
            'all_selected_tasks_published': set(info['task_ids']) == set(submission),
            'within_public_clock': time.time() - info['started_unix'] <= info['max_seconds'] + 30,
            'real_nvarc_answers_preserved': bool(preserved) and all(preserved),
            'direct_filled_or_replaced_a_slot': bool(filled) or bool(replaced),
            'nvarc_training_health_verified': set(info['primary_task_ids']) <= healthy,
            'nvarc_primary_inference_completed': inference['passed'],
        }
    report = {'scope': info['scope'], 'checks': checks, 'passed': all(checks.values()),
              'fallback_mode': 'direct' if direct_mode else 'agent',""")
    atext = replace_once(atext, "    checks = {\n        'live_kgmon_routing_canary': read(run_directory / 'KGMON_GPU_CANARY.json').get('passed') is True,",
                         "    checks = {} if direct_mode else {  # the routing canary does not run in direct mode\n"
                         "        'live_kgmon_routing_canary': read(run_directory / 'KGMON_GPU_CANARY.json').get('passed') is True,")
    compile(atext, "acceptance_cell", "exec")
    put(acceptance_cell, atext)
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--model-dataset", default="")
    ap.add_argument("--wheel-dataset", default="")
    ap.add_argument("--wheel-lock-sha256", default="")
    ap.add_argument("--server-extra-arg", action="append", default=[])
    ap.add_argument("--no-prefix-caching", action="store_true")
    args = ap.parse_args()
    global MODEL_DATASET, WHEEL_DATASET, WHEEL_LOCK_SHA256, SERVER_EXTRA_ARGS, PREFIX_CACHING
    MODEL_DATASET = args.model_dataset
    WHEEL_DATASET, WHEEL_LOCK_SHA256 = args.wheel_dataset, args.wheel_lock_sha256
    SERVER_EXTRA_ARGS, PREFIX_CACHING = args.server_extra_arg, not args.no_prefix_caching
    nb = build()
    args.output.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "cells": len(nb["cells"])}))


if __name__ == "__main__":
    main()
