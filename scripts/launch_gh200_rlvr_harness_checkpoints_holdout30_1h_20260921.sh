#!/usr/bin/env bash
set -Eeuo pipefail

# Matched one-hour holdout30 evaluation of the base model and four cumulative
# RLVR policy adapters.  The single wall clock includes model startup, all
# generation, shutdown, and scoring preparation.

WORK=${WORK:-/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_checkpoints_12_19_34_48_holdout30_1h_20260921}
SETUP=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
BUNDLE=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r17_20260920/bundle
SOURCE="$BUNDLE/harness"
RLVR="$BUNDLE/rlvr"
PYTHON="$SETUP/venv-lego/bin/python"
MODEL=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
TOKENIZER="$SETUP/reference-tokenizer"
CHALLENGES=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
SOLUTIONS=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
SCORER=/tmp/independent_rescore_opencode_records.py
ADAPTER12=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r16_20260920/work/campaign/update_012/policy_adapter
ADAPTER19=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r17_20260920/work/continuation/campaign/update_019/policy_adapter
ADAPTER34=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r17_20260920/work/continuation/campaign/update_034/policy_adapter
ADAPTER48=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r22_20260921/work/campaign/update_048/policy_adapter
PORT=18081
OUTER_SECONDS=3600
SEED=2026092101

export PATH="$SETUP/venv-lego/bin:/usr/local/bin:/usr/bin:/bin"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$SETUP/cache/hf" VLLM_CACHE_ROOT="$SETUP/cache/vllm"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1

[[ ! -e "$WORK" ]] || { echo "refusing to overwrite $WORK" >&2; exit 72; }
for path in "$CHALLENGES" "$SOLUTIONS" "$SCORER" \
  "$ADAPTER12/adapter_model.safetensors" "$ADAPTER19/adapter_model.safetensors" \
  "$ADAPTER34/adapter_model.safetensors" "$ADAPTER48/adapter_model.safetensors"; do
  [[ -f "$path" ]] || { echo "missing required file: $path" >&2; exit 73; }
done

mkdir "$WORK"
exec 9>"$SETUP/gpu.lock"
flock -n 9 || { echo 'GH200 GPU lock is occupied' >&2; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo 'GH200 has an active compute process; refusing to interfere' >&2
  exit 76
fi

server_pid=''
runner_pids=()
proxy_pids=()
cleanup() {
  local pid
  for pid in "${runner_pids[@]}" "${proxy_pids[@]}" "$server_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "${runner_pids[@]}" "${proxy_pids[@]}" "$server_pid"; do
    [[ -z "$pid" ]] || wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

cp "$CHALLENGES" "$WORK/challenges.json"
printf '{}\n' >"$WORK/empty.json"
"$PYTHON" - "$WORK" "$CHALLENGES" "$SOLUTIONS" "$MODEL" \
  "$ADAPTER12" "$ADAPTER19" "$ADAPTER34" "$ADAPTER48" <<'PY'
import hashlib, json, pathlib, sys
out, challenges_path, solutions_path, model, *adapters = map(pathlib.Path, sys.argv[1:])
challenges = json.loads(challenges_path.read_text())
solutions = json.loads(solutions_path.read_text())
assert len(challenges) == 30 and set(challenges) == set(solutions)
assert all(set(q) == {"input"} for task in challenges.values() for q in task["test"])
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()
panel = {
    "schema": "arc2-rlvr-harness-holdout30-v1",
    "selection": "frozen public evaluation holdout30",
    "task_ids": list(challenges),
    "task_count": len(challenges),
    "query_count": sum(len(x["test"]) for x in challenges.values()),
    "challenges_sha256": sha(challenges_path),
    "solutions_sha256": sha(solutions_path),
    "actor_query_answers_present": False,
}
(out / "PANEL.json").write_text(json.dumps(panel, indent=2) + "\n")
steps = (12, 19, 34, 48)
checkpoints = {}
for step, adapter in zip(steps, adapters, strict=True):
    checkpoints[str(step)] = {
        "adapter": str(adapter),
        "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
    }
plan = {
    "schema": "arc2-rlvr-harness-checkpoints-holdout30-1h-plan-v1",
    "status": "prepared_to_start",
    "comparison": "base and cumulative checkpoints 12, 19, 34, 48 concurrently on one BF16 vLLM server",
    "base_model": str(model), "checkpoints": checkpoints,
    "arms": ["base", "checkpoint_12", "checkpoint_19", "checkpoint_34", "checkpoint_48"],
    "concurrency_per_arm": 3, "total_concurrency": 15,
    "shared_startup_through_cleanup_seconds": 3600,
    "task_seconds": 1200, "same_sampling_seed": 2026092101,
    "query_labels_visible_to_generation": False,
    "host_scoring_after_all_arms_terminate": True,
    "token_accounting": "per-arm transparent HTTP capture with server usage events",
    "promotion_claim": False,
}
(out / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
PY

started=$(date +%s)
"$PYTHON" - "$WORK" "$started" <<'PY'
import json, pathlib, sys
(pathlib.Path(sys.argv[1]) / "STARTED.json").write_text(json.dumps({"started_unix": int(sys.argv[2]), "phase": "server_starting"}, indent=2) + "\n")
PY

setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --tokenizer "$TOKENIZER" \
  --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len 65536 --max-num-seqs 15 \
  --max-num-batched-tokens 24576 --gpu-memory-utilization 0.90 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,15]}' \
  --enable-lora --max-lora-rank 32 --max-loras 4 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --generation-config vllm \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --lora-modules "checkpoint_12=$ADAPTER12" "checkpoint_19=$ADAPTER19" \
    "checkpoint_34=$ADAPTER34" "checkpoint_48=$ADAPTER48" \
  >"$WORK/server.log" 2>&1 &
server_pid=$!

ready=0
for _ in $(seq 1 480); do
  kill -0 "$server_pid" 2>/dev/null || { echo 'vLLM exited during startup' >&2; exit 77; }
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$WORK/MODELS.json" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout' >&2; exit 78; }

elapsed=$(( $(date +%s) - started ))
remaining=$(( OUTER_SECONDS - elapsed ))
[[ "$remaining" -gt 120 ]] || { echo "only $remaining seconds remain after startup" >&2; exit 79; }
"$PYTHON" - "$WORK" "$remaining" <<'PY'
import json, pathlib, sys, time
p = pathlib.Path(sys.argv[1]) / "SERVER_READY.json"
p.write_text(json.dumps({"ready_unix": int(time.time()), "generation_seconds_remaining": int(sys.argv[2])}, indent=2) + "\n")
PY

arms=(base checkpoint_12 checkpoint_19 checkpoint_34 checkpoint_48)
ports=(18420 18421 18422 18423 18424)
for i in "${!arms[@]}"; do
  arm=${arms[$i]}; proxy_port=${ports[$i]}
  mkdir "$WORK/$arm"
  upstream_model=qwen38-nvfp4
  [[ "$arm" == base ]] || upstream_model="$arm"
  setsid "$PYTHON" "$BUNDLE/capture_openai_http_traffic_eval_v3.py" \
    --listen-host 127.0.0.1 --listen-port "$proxy_port" \
    --upstream-host 127.0.0.1 --upstream-port "$PORT" \
    --capture-root "$WORK/$arm/capture" --include-usage \
    --client-model-id qwen38-nvfp4 --upstream-model-id "$upstream_model" \
    >"$WORK/$arm/proxy.log" 2>&1 &
  proxy_pids+=("$!")
done
sleep 2

for i in "${!arms[@]}"; do
  arm=${arms[$i]}; proxy_port=${ports[$i]}
  setsid env ARC_OPENCODE_SAMPLING_SEED="$SEED" \
    ARC_RLVR_SOURCE="$SOURCE" ARC_RLVR_SETUP="$SETUP" \
    "$PYTHON" -u "$RLVR/rlvr_harness_native_entry.py" \
    --single-code-only --airv-mode single --prompt-only-test-inputs --board-encoding digits \
    --disable-runtime-recovery --disable-direct-candidates --rlm-training-context \
    --deadline-seconds "$remaining" --final-buffer-seconds 60 --task-budget-seconds 1200 \
    --context-size 65536 --output-limit 32768 --opencode-variant xhigh \
    --stop-on-training-pass --detailed-training-feedback --concurrency 3 \
    --autonomous-artifact-contract --solver-tool-first --repeated-observation-guard \
    --max-unmodified-solver-steps 6 --no-write-rescue-timeout inf \
    --no-write-rescue-variant xhigh --no-write-rescue-max-steps 0 \
    --no-write-rescue-disable-thinking --rlm-compaction-policy qwen27_nonthinking_matched \
    --challenges "$WORK/challenges.json" --nvarc-submission "$WORK/empty.json" \
    --output "$WORK/$arm/submission.json" --records-output "$WORK/$arm/records.json" \
    --scratch-root "$WORK/$arm/scratch" --base-url "http://127.0.0.1:$proxy_port" \
    --model-id qwen38-nvfp4 --opencode-bin /home/ubuntu/.opencode/bin/opencode \
    --bwrap-bin /usr/bin/bwrap --opencode-sandbox --sandbox-network-mode isolated \
    >"$WORK/$arm/runner.log" 2>&1 &
  runner_pids+=("$!")
done

returncodes=()
set +e
for pid in "${runner_pids[@]}"; do wait "$pid"; returncodes+=("$?"); done
set -e
runner_pids=()
for pid in "${proxy_pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true; done
for pid in "${proxy_pids[@]}"; do wait "$pid" 2>/dev/null || true; done
proxy_pids=()
kill -TERM -- "-$server_pid" 2>/dev/null || kill -TERM "$server_pid" 2>/dev/null || true
wait "$server_pid" 2>/dev/null || true
server_pid=''

for arm in "${arms[@]}"; do
  if [[ -f "$WORK/$arm/records.json" ]]; then
    "$PYTHON" "$SCORER" --records "$WORK/$arm/records.json" \
      --solutions "$SOLUTIONS" --output "$WORK/$arm/SCORE.json"
  fi
done

finished=$(date +%s)
"$PYTHON" - "$WORK" "$started" "$finished" "${returncodes[@]}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1]); started, finished = map(int, sys.argv[2:4])
codes = list(map(int, sys.argv[4:])); names = ["base", "checkpoint_12", "checkpoint_19", "checkpoint_34", "checkpoint_48"]
def read(path):
    try: return json.loads(path.read_text())
    except Exception: return None
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
def usage(arm):
    rows=[]
    for path in sorted((root / arm / "capture").glob("*/usage.json")):
        value=read(path) or {}
        if value.get("usage_observed") and isinstance(value.get("usage"), dict): rows.append(value["usage"])
    return {"available": bool(rows), "request_count": len(rows),
            "prompt_tokens": sum(int(x.get("prompt_tokens",0)) for x in rows),
            "completion_tokens": sum(int(x.get("completion_tokens",0)) for x in rows),
            "total_tokens": sum(int(x.get("total_tokens",0)) for x in rows)}
arms={}
for name, code in zip(names, codes, strict=True):
    score=read(root/name/"SCORE.json"); tokens=usage(name)
    hits=int((score or {}).get("query_top2",0)); tasks=int((score or {}).get("task_count",0))
    arms[name]={"returncode":code,"score":score,"tokens":tokens,
      "records_sha256":sha(root/name/"records.json"),"score_sha256":sha(root/name/"SCORE.json"),
      "correct_outputs_per_shared_startup_cleanup_hour":hits*3600/max(1,finished-started),
      "official_top2_points_per_shared_startup_cleanup_hour":float((score or {}).get("official_top2_points") or 0)*3600/max(1,finished-started)}
result={"schema":"arc2-rlvr-harness-checkpoints-holdout30-1h-result-v1",
 "status":"complete" if all(c==0 for c in codes) and all(x["score"] for x in arms.values()) else "arm_failure",
 "started_unix":started,"finished_unix":finished,"shared_startup_to_cleanup_seconds":finished-started,
 "panel":read(root/"PANEL.json"),"plan":read(root/"PLAN.json"),"arms":arms,
 "query_labels_visible_to_generation":False,"promotion_gate_passed":False,
 "promotion_note":"Host audit and uncertainty analysis required before any promotion decision"}
(root/"RESULT.json").write_text(json.dumps(result,indent=2)+"\n")
(root/"TERMINAL").write_text(str(finished)+"\n")
print(json.dumps(result,indent=2))
PY

exit "$(( returncodes[0] != 0 || returncodes[1] != 0 || returncodes[2] != 0 || returncodes[3] != 0 || returncodes[4] != 0 ))"
