#!/usr/bin/env python3
"""Build the handoff repair and live routing canary from immutable KGMon v14."""
import copy
import hashlib
import json
from pathlib import Path

from create_arcsmith_kgmon_targeting_20260927 import (
    assignment,
    reduce_source_indentation,
    repair_kgmon_handoff_guard,
    replace_once,
)
from repair_arcsmith_nvarc_runtime_20260925 import code, put, replace_assignment, source


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'work/arcsmith_kgmon_routing_20260927/upload/size_repair/uploaded_source.ipynb'
BASE_SHA = '59d737a526367800f8a04eb948962eed1c0e0e0591a02bb2403169707c67ff2a'
OUTPUT = ROOT / 'notebooks/arc2026-nvarc-arcsmith-kgmon25-handoff-repair-20260928.ipynb'
HELPER = 'scripts/arcsmith_kgmon_gpu_canary_20260927.py'

LIVE_CANARY = '''def run_public_routing_canary():
    """Use the live model and production runner on separate, explicit fixtures."""
    global RUNNER
    if HIDDEN_RERUN or not INLINE_VALIDATION_INFO.get("enabled"):
        return
    from arc_decoder import getter_kgmon
    from scripts.arcsmith_kgmon_gpu_canary_20260927 import prepare_canary, audit_canary
    directory = WORK / "routing_canary"
    info = prepare_canary(directory, getter_kgmon)
    protected = [Path("/kaggle/working") / name for name in (
        "submission.json", "nvarc_submission.json", "nvarc_slot_report.json")]
    before = {str(path): digest(path) for path in protected}
    budget = min(600, int(remaining() - ARCHIVE_RESERVE - 600))
    if budget < 180:
        raise RuntimeError("Insufficient public time for routing canary and ARC panel")
    cmd = runner_command(directory / "challenges.json", directory / "baseline.json",
                         directory, info["job_ids"], SETTINGS["concurrency"], budget)
    cmd[cmd.index("--slot-report") + 1] = str(directory / "slots.json")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(STATE["bundle"]["path"])
    env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"
    env["PYTHONUNBUFFERED"] = "1"
    libs = STATE.get("wheelhouse", {}).get("cuda_library_dirs", [])
    if libs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")])
    started = now()
    phase = {"started_unix": started, "budget_seconds": budget, "argv": cmd,
             "scope": "synthetic routing fixtures; no accuracy score"}
    with (directory / "runner.log").open("w") as log:
        RUNNER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  env=env, start_new_session=True)
        try:
            last = 0
            while RUNNER.poll() is None and now() < started + budget and not STOP_EVENT.is_set():
                if now() - last >= 20:
                    emit_runtime_progress("routing_canary", RUNNER, WORK / "vllm_server.log", started + budget)
                    last = now()
                time.sleep(2)
        finally:
            terminate_process(RUNNER, grace=5)
            phase["returncode"] = RUNNER.returncode
            RUNNER = None
    phase["finished_unix"] = now()
    report = audit_canary(directory)
    report["checks"]["canary_artifact_audit_passed"] = report.get("passed") is True
    report["checks"]["runner_succeeded"] = phase["returncode"] == 0
    report["checks"]["real_panel_files_unchanged"] = before == {str(p): digest(p) for p in protected}
    report["phase"] = phase
    report["passed"] = all(report["checks"].values())
    write_json("KGMON_GPU_CANARY.json", report)
    STATE["phases"]["routing_canary"] = phase
    print("KGMON GPU ROUTING CANARY:", json.dumps(report, sort_keys=True), flush=True)
    # Keep the real ARC panel running even when this check fails. Final acceptance
    # requires both results, and preserves the evidence rather than masking it.


'''


def build():
    raw = BASE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE_SHA
    nb = repair_kgmon_handoff_guard(copy.deepcopy(json.loads(raw)))
    module = next(c for c in nb['cells'] if source(c).startswith('%%writefile ')
                  and source(c).splitlines()[0].endswith('/src/modules/opencode_arc_runner.py'))
    head, body = source(module).split('\n', 1)
    # Representation only: exact AST/string equality is enforced by the helper.
    put(module, head + '\n' + reduce_source_indentation(body))
    prefix = head.split('/src/modules/', 1)[0].removeprefix('%%writefile ')
    helper = code('%%writefile ' + prefix + '/' + HELPER + '\n' + (ROOT / HELPER).read_text())
    nb['cells'].insert(nb['cells'].index(module) + 1, helper)
    runtime = next(c for c in nb['cells'] if 'def runner_command(' in source(c))
    text = replace_once(source(runtime), 'def main():', LIVE_CANARY + 'def main():')
    text = replace_once(text, '        model_admission_request()\n',
                        '        model_admission_request()\n        run_public_routing_canary()\n')
    text = replace_once(text, '            if phase_dir.is_dir():',
                        '            if phase_dir.is_dir() and phase_dir.name != "routing_canary":')
    put(runtime, text)
    acceptance = next(c for c in nb['cells'] if 'def finish_inline_acceptance(' in source(c))
    text = replace_once(source(acceptance), "    checks = {\n", "    checks = {\n"
                        "        'live_kgmon_routing_canary': "
                        "read(run_directory / 'KGMON_GPU_CANARY.json').get('passed') is True,\n")
    put(acceptance, text)
    manifest_cell = next(c for c in nb['cells'] if 'INLINE_SOURCE_SHA256 = ' in source(c))
    manifest = assignment(source(manifest_cell), 'INLINE_SOURCE_SHA256')
    for cell in (module, helper):
        head, body = source(cell).split('\n', 1)
        manifest[head.split('/bundle/', 1)[1]] = hashlib.sha256(body.encode()).hexdigest()
    put(manifest_cell, replace_assignment(source(manifest_cell), 'INLINE_SOURCE_SHA256', manifest))
    nb['metadata']['arc2026_readable_source']['inline_source_files'] = manifest
    nb['metadata']['arcsmith_public_routing_canary'] = {
        'base_v14_sha256': BASE_SHA, 'max_seconds': 600,
        'scope': 'public-only synthetic fixtures with real GPU model; excluded from ARC scoring',
    }
    put(nb['cells'][0], source(nb['cells'][0]) + '''

### Public GPU integration check
The visible run also uses the real ARCsmith model and the same runner on an
isolated synthetic routing fixture. Eight filled answer pairs provide two
lowest-quartile selections: a novel replacement and a duplicate to skip.
A missing-answer task can start only after both selected tasks finish.
Fixture answers and KGMon values are test inputs, not NVARC predictions or ARC
accuracy evidence. They never enter the real panel's submission or scores.
This extra check has a ten-minute cap within the existing 70-minute public
clock. It is disabled on private reruns. Private settings remain unchanged.
''')
    for cell in nb['cells']:
        cell.pop('id', None)
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
    payload = copy.deepcopy(nb)
    for cell in payload['cells']:
        cell['source'] = ''.join(cell['source'])
    assert len(json.dumps(payload).encode()) < 1024 * 1024
    return nb


if __name__ == '__main__':
    notebook = build()
    OUTPUT.write_text(json.dumps(notebook, indent=1) + '\n')
    print(OUTPUT)
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
