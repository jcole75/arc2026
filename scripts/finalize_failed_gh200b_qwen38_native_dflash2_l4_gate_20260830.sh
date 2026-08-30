#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_native_dflash2_l4_gate_gh200b_20260830
archive=/media/jcole75/8T/arc2026-runs/qwen38_native_dflash2_l4_gate_gh200b_20260830
container=qwen38-nvfp4-opencode-taskgroup-c30

[[ ! -e "$archive" ]]
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -f '$remote_root/FAILED' -a -s '$remote_root/mtp2.json' -a -s '$remote_root/dflash2.warmup.json' -a -s '$remote_root/dflash2.server.log'; test \"\$(sudo docker inspect '$container' --format '{{.State.Running}}')\" = true; curl -fsS --max-time 10 http://127.0.0.1:8000/health >/dev/null"
stage=$(mktemp -d "${archive}.staging.XXXXXX")
cleanup() { [[ ! -d "$stage" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
rsync -a --checksum "$host:$remote_root/" "$stage/"
cp --reflink=auto \
  "$repo/docs/experiments/qwen38_native_dflash2_l4_gate_gh200b_plan_20260830.json" \
  "$repo/scripts/run_gh200b_qwen38_native_dflash2_l4_gate_20260830.sh" \
  "$repo/scripts/wait_launch_collect_gh200b_qwen38_native_dflash2_l4_gate_20260830.sh" \
  "$repo/scripts/benchmark_vllm_multiturn_spec_decode.py" \
  "$repo/scripts/compare_vllm_spec_decode_benchmarks.py" "$stage/"
python3 - "$stage" <<'PY'
import json,pathlib,statistics,sys
root=pathlib.Path(sys.argv[1])
mtp=json.loads((root/'mtp2.json').read_text())
warm=json.loads((root/'dflash2.warmup.json').read_text())
rates=[float(x['aggregate_completion_tokens_per_second']) for x in mtp['repetitions']]
partial=[float(x['aggregate_completion_tokens_per_second']) for x in warm['repetitions']]
result={
  'format_version':1,
  'promoted':False,
  'reason':'dflash_protocol_http500_invalid_tool_call_json',
  'classification':'infrastructure_fit_valid_protocol_invalid',
  'mtp2_matched_benchmark_complete':True,
  'mtp2_median_completion_tokens_per_second':statistics.median(rates),
  'dflash2_matched_benchmark_complete':False,
  'dflash2_warmup_completion_tokens_per_second':partial[0],
  'dflash2_warmup_tokens':warm['repetitions'][0]['completion_tokens'],
  'dflash2_warmup_draft_acceptance_evidence':{'accepted_tokens':106,'draft_tokens':146,'acceptance':106/146},
  'failure_evidence':'server returned HTTP 500 for malformed DFlash tool-call JSON and then exited during the first matched multi-turn repetition',
  'quality_gate_allowed':False,
  'resource_restored':True,
}
(root/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
(root/'REJECTED_PROTOCOL_FAILURE').write_text('DFlash2 K=7 rejected: malformed tool-call JSON caused HTTP 500 and server exit.\n')
print(json.dumps(result,sort_keys=True))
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
printf '[%s] sealed native DFlash2 K=7 protocol rejection: %s\n' "$(date -Is)" "$archive"
