#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_k4_l4_gate_gh200b_20260830
control_archive=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_l4_gate_gh200b_20260830
failed_copy=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_k4_l4_gate_gh200b_20260830.failed
archive=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_k4_l4_gate_gh200b_20260830
container=qwen38-nvfp4-opencode-taskgroup-c30

[[ ! -e "$archive" ]]
(cd "$control_archive" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$control_archive/RESULT_COMPLETE" && -s "$control_archive/mtp2.json" ]]
if [[ -e "$failed_copy" ]]; then
  [[ -f "$failed_copy/FAILED" && -s "$failed_copy/dflash2_k4.warmup.json" && -s "$failed_copy/dflash2_k4.server.log" ]]
fi
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -f '$remote_root/FAILED' -a -s '$remote_root/dflash2_k4.warmup.json' -a -s '$remote_root/dflash2_k4.server.log'; test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true; curl -fsS --max-time 10 http://127.0.0.1:8000/health >/dev/null"

stage=$(mktemp -d "${archive}.staging.XXXXXX")
cleanup() { [[ ! -d "$stage" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
rsync -a --checksum "$host:$remote_root/" "$stage/"
cp --reflink=auto "$control_archive/mtp2.json" "$stage/mtp2.control.json"
cp --reflink=auto \
  "$repo/docs/experiments/qwen38_native_dflash2_k4_l4_gate_gh200b_plan_20260830.json" \
  "$repo/scripts/run_gh200b_qwen38_native_dflash2_k4_l4_gate_20260830.sh" \
  "$repo/scripts/wait_launch_collect_gh200b_qwen38_native_dflash2_k4_l4_gate_20260830.sh" \
  "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
  "$repo/scripts/compare_matched_spec_decode_benchmarks.py" "$stage/"
python3 - "$stage" <<'PY'
import json
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1])
mtp2 = json.loads((root / "mtp2.control.json").read_text())
warm = json.loads((root / "dflash2_k4.warmup.json").read_text())
control_rates = [float(item["aggregate_completion_tokens_per_second"]) for item in mtp2["repetitions"]]
warm_rep = warm["repetitions"][0]
metrics = warm_rep.get("speculative_metric_delta", {})
accepted = float(metrics.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0))
drafted = float(metrics.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0))
result = {
    "format_version": 1,
    "candidate_id": "dflash2_k4",
    "promoted": False,
    "reason": "dflash2_k4_protocol_http500_invalid_tool_call_json",
    "classification": "infrastructure_fit_valid_protocol_invalid",
    "mtp2_matched_benchmark_complete": True,
    "mtp2_median_completion_tokens_per_second": statistics.median(control_rates),
    "dflash2_k4_matched_benchmark_complete": False,
    "dflash2_k4_warmup_completion_tokens_per_second": float(warm_rep["aggregate_completion_tokens_per_second"]),
    "dflash2_k4_warmup_tokens": int(warm_rep["completion_tokens"]),
    "dflash2_k4_warmup_draft_acceptance_evidence": {
        "accepted_tokens": accepted,
        "draft_tokens": drafted,
        "acceptance": accepted / drafted if drafted else None,
    },
    "dflash2_k4_loaded_memory_mib": int((root / "dflash2_k4.loaded_memory_mib.txt").read_text().strip()),
    "maximum_process_memory_mib": 23000,
    "failure_evidence": "server returned HTTP 500 for malformed DFlash2 K4 tool-call JSON and then exited during the first matched multi-turn repetition",
    "quality_gate_allowed": False,
    "resource_restored": True,
}
(root / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
(root / "REJECTED_PROTOCOL_FAILURE").write_text(
    "DFlash2 K=4 rejected: malformed tool-call JSON caused HTTP 500 and server exit.\n"
)
print(json.dumps(result, sort_keys=True))
PY
touch "$stage/RESULT_COMPLETE"
rm -f "$stage/SHA256SUMS"
manifest=$(mktemp)
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$stage/SHA256SUMS"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
trap - EXIT
printf '[%s] sealed native DFlash2 K=4 protocol rejection: %s\n' "$(date -Is)" "$archive"
