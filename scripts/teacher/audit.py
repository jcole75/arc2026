#!/usr/bin/env python3
"""Audit 20 verified standalone targets against original student prompt premises."""
import argparse
import json
import subprocess
from pathlib import Path

from common import audit_target, digest, file_hash, load_panel, now, read_jsonl, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    panel = load_panel(out)
    manifest = json.loads((out / "manifest.json").read_text())
    expected = manifest["summary"]["artifacts_sha256"]["verified_targets.jsonl"]
    if file_hash(out / "verified_targets.jsonl") != expected:
        raise SystemExit("Verified-target file hash mismatch")
    targets = read_jsonl(out / "verified_targets.jsonl")[:20]
    if len(targets) != 20:
        raise SystemExit("20 verified targets are required for this audit")
    entries = {t["task_id"]: t for t in manifest["per_task"]}
    names = {t["task_id"]: f'{t["task_id"]}_{entries[t["task_id"]]["failed_student_test_indices"][0]}_a1.json.gz'
             for t in targets}
    # Export original premises only. The wrong student answer and reasoning are not read into this process.
    script = '''import gzip,hashlib,json
from pathlib import Path
p=Path(RUN_PATH)/"traces"
result={}
for tid,name in NAMES.items():
    raw=(p/name).read_bytes()
    trace=json.loads(gzip.decompress(raw))
    result[tid]={"trace_sha256":hashlib.sha256(raw).hexdigest(),"messages":trace["messages"]}
print(json.dumps(result))
'''.replace("RUN_PATH", repr(manifest["source"]["run"])).replace("NAMES", repr(names))
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                             manifest["source"]["ssh_host"], "python3 -"], input=script, text=True,
                            capture_output=True, timeout=120, check=True)
    originals = json.loads(result.stdout)
    checks = []
    for target in targets:
        tid = target["task_id"]
        entry = entries[tid]
        index = entry["failed_student_test_indices"][0]
        original = originals[tid]
        if original["trace_sha256"] != entry["failed_trace_sha256"][str(index)]:
            raise SystemExit("Student trace drift: " + tid)
        content = "\n".join(m.get("content", "") for m in original["messages"])
        all_grids = [pair[k] for pair in panel["tasks"][tid]["train"] for k in ("input", "output")]
        test_input = panel["tasks"][tid]["test"][index]["input"]
        check = {"task_id": tid, "target_sha256": digest(target), "student_trace_sha256": original["trace_sha256"],
                 "student_messages_sha256": digest(original["messages"]),
                 "all_training_grids_in_student_prompt": all(json.dumps(grid) in content for grid in all_grids),
                 "source_failed_test_input_in_student_prompt": json.dumps(test_input) in content,
                 "standalone_program_and_explanation_audit_errors": audit_target(target),
                 "complete_program_and_all_test_predictions": bool(target["program"]) and
                       len(target["predicted_test_outputs"]) == len(panel["tasks"][tid]["test"]),
                 "exported_messages_omit_repair_exchanges": len(target["messages"]) == 2 and
                       target["messages"][0]["role"] == "user" and target["messages"][1]["role"] == "assistant"}
        check["passed"] = (check["all_training_grids_in_student_prompt"] and
                           check["source_failed_test_input_in_student_prompt"] and
                           not check["standalone_program_and_explanation_audit_errors"] and
                           check["complete_program_and_all_test_predictions"] and
                           check["exported_messages_omit_repair_exchanges"])
        checks.append(check)
    write_json(out / "host/student_prompt_premises20.json", originals)
    audit = {"schema": "arc2-c5-standalone-audit20-v1", "audited_ct": now(), "count": 20,
             "selection": "first 20 verified targets in frozen task order", "checks": checks,
             "passed": all(c["passed"] for c in checks), "failed_count": sum(not c["passed"] for c in checks),
             "original_premises_file_sha256": file_hash(out / "host/student_prompt_premises20.json"),
             "script_sha256": file_hash(__file__),
             "scope": "Original prompt premises and standalone target integrity; no student wrong answer/reasoning exported"}
    write_json(out / "host/standalone_audit20.json", audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "checks"}, indent=2))
    if not audit["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
