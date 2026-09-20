#!/usr/bin/env bash
set -Eeuo pipefail

# Matched, task-disjoint evaluation of the frozen base and RL checkpoints
# 4/8/12.  This is intentionally a successor job: it refuses to start until
# the complete 12-update campaign is terminal and the GH200 lock is free.

RUN_ROOT=${RUN_ROOT:-/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r16_20260920}
WORK=${WORK:-/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r16_dev8_checkpoints_v3_20260920}
SETUP=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
BUNDLE="$RUN_ROOT/bundle"
CAMPAIGN="$RUN_ROOT/work/campaign"
SOURCE="$BUNDLE/harness"
RLVR="$BUNDLE/rlvr"
PYTHON="$SETUP/venv-lego/bin/python"
MODEL=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-1d4bf0f2-20260829
TOKENIZER="$SETUP/reference-tokenizer"
DATA="$SETUP/dataset_official_v1"
PORT=18081

export PATH="$SETUP/venv-lego/bin:/usr/local/bin:/usr/bin:/bin"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$SETUP/cache/hf" VLLM_CACHE_ROOT="$SETUP/cache/vllm"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1

[[ -f "$CAMPAIGN/TERMINAL" ]] || { echo '12-update campaign is not terminal' >&2; exit 71; }
[[ ! -e "$WORK" ]] || { echo "refusing to overwrite $WORK" >&2; exit 72; }
for step in 004 008 012; do
  [[ -f "$CAMPAIGN/update_${step}/RESULT.json" ]] || { echo "missing update $step result" >&2; exit 73; }
  [[ -f "$CAMPAIGN/update_${step}/policy_adapter/adapter_model.safetensors" ]] || { echo "missing update $step adapter" >&2; exit 74; }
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

"$PYTHON" - "$DATA" "$WORK" <<'PY'
import hashlib, json, pathlib, sys
data, out = map(pathlib.Path, sys.argv[1:])
ids = ["136b0064", "3ac3eb23", "cb227835", "b91ae062",
       "fea12743", "7b5033c1", "0ca9ddb6", "2697da3f"]
manifest = json.loads((data / "MANIFEST.json").read_text())
challenges = json.loads((data / "actor/development_challenges.json").read_text())
assert set(ids).issubset(challenges)
assert not (set(ids) & set(manifest["splits"]["train"]["task_ids"]))
panel = {task_id: challenges[task_id] for task_id in ids}
assert all(set(query) == {"input"} for task in panel.values() for query in task["test"])
raw = json.dumps(panel, sort_keys=True, separators=(",", ":")).encode()
(out / "challenges.json").write_text(json.dumps(panel) + "\n")
(out / "empty.json").write_text("{}\n")
(out / "PANEL.json").write_text(json.dumps({
    "schema": "arc2-rlvr-harness-checkpoint-dev8-v3",
    "selection": "frozen task-disjoint dev8 used by the prior update2 comparison",
    "task_ids": ids,
    "task_count": len(ids),
    "query_count": sum(len(panel[x]["test"]) for x in ids),
    "challenges_sha256": hashlib.sha256(raw).hexdigest(),
    "source_manifest_sha256": hashlib.sha256((data / "MANIFEST.json").read_bytes()).hexdigest(),
    "actor_query_answers_present": False,
    "task_disjoint_from_rlvr_train": True,
}, indent=2) + "\n")
PY

"$PYTHON" - "$CAMPAIGN" "$WORK" "$MODEL" <<'PY'
import hashlib, json, pathlib, sys
campaign, out, model = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
checkpoints = {}
for step in (4, 8, 12):
    root = campaign / f"update_{step:03d}"
    result = json.loads((root / "RESULT.json").read_text())
    assert result["status"] == "PASS" and result["changed_adapter_tensors"] > 0
    checkpoints[str(step)] = {
        "adapter": str(root / "policy_adapter"),
        "adapter_sha256": sha(root / "policy_adapter/adapter_model.safetensors"),
        "update_result_sha256": sha(root / "RESULT.json"),
    }
plan = {
    "schema": "arc2-rlvr-harness-checkpoint-dev8-plan-v3",
    "status": "prepared_to_start",
    "fixes_from_v1": ["use current usage-capture proxy", "use bounded 1200-second task timeout compatible with 3600-second outer deadline"],
    "fixes_from_v2": ["bind every OpenCode client to canonical qwen38-nvfp4 identity", "route canonical request IDs to per-arm vLLM LoRA IDs at the audited proxy boundary"],
    "comparison": "frozen base and checkpoints 4/8/12 concurrently on one BF16 vLLM server",
    "base_model": str(model),
    "checkpoints": checkpoints,
    "arms": ["base", "checkpoint_4", "checkpoint_8", "checkpoint_12"],
    "concurrency_per_arm": 2,
    "total_concurrency": 8,
    "outer_seconds": 3600,
    "task_seconds": 1200,
    "same_sampling_seed": 2026092001,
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
path = pathlib.Path(sys.argv[1]) / "STARTED.json"
path.write_text(json.dumps({"started_unix": int(sys.argv[2]), "phase": "server_starting"}, indent=2) + "\n")
PY

setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --tokenizer "$TOKENIZER" \
  --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --max-model-len 65536 --max-num-seqs 8 \
  --max-num-batched-tokens 16384 --gpu-memory-utilization 0.90 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --enable-lora --max-lora-rank 32 --max-loras 3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --generation-config vllm \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --lora-modules \
    "checkpoint_4=$CAMPAIGN/update_004/policy_adapter" \
    "checkpoint_8=$CAMPAIGN/update_008/policy_adapter" \
    "checkpoint_12=$CAMPAIGN/update_012/policy_adapter" \
  >"$WORK/server.log" 2>&1 &
server_pid=$!

ready=0
for _ in $(seq 1 480); do
  kill -0 "$server_pid" 2>/dev/null || { echo 'vLLM exited during startup' >&2; exit 77; }
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$WORK/MODELS.json" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout' >&2; exit 78; }

arms=(base checkpoint_4 checkpoint_8 checkpoint_12)
ports=(18420 18421 18422 18423)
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
  setsid env ARC_OPENCODE_SAMPLING_SEED=2026092001 \
    ARC_RLVR_SOURCE="$SOURCE" ARC_RLVR_SETUP="$SETUP" \
    "$PYTHON" -u "$RLVR/rlvr_harness_native_entry.py" \
    --single-code-only --airv-mode single --prompt-only-test-inputs --board-encoding digits \
    --disable-runtime-recovery --disable-direct-candidates --rlm-training-context \
    --deadline-seconds 3600 --final-buffer-seconds 60 --task-budget-seconds 1200 \
    --context-size 65536 --output-limit 32768 --opencode-variant xhigh \
    --stop-on-training-pass --detailed-training-feedback --concurrency 2 \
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
    "$PYTHON" "$SOURCE/scripts/independent_rescore_opencode_records.py" \
      --records "$WORK/$arm/records.json" \
      --solutions "$DATA/grader/development_solutions.json" \
      --output "$WORK/$arm/SCORE.json"
  fi
done

finished=$(date +%s)
"$PYTHON" - "$WORK" "$started" "$finished" "${returncodes[@]}" <<'PY'
import hashlib, json, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1]); started, finished = map(int, sys.argv[2:4])
codes = list(map(int, sys.argv[4:])); names = ["base", "checkpoint_4", "checkpoint_8", "checkpoint_12"]
def read(path):
    try: return json.loads(path.read_text())
    except Exception: return None
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
def usage(arm):
    rows = []
    for path in sorted((root / arm / "capture").glob("*/usage.json")):
        value = read(path) or {}
        if value.get("usage_observed") and isinstance(value.get("usage"), dict): rows.append(value["usage"])
    return {
        "available": bool(rows), "request_count": len(rows),
        "prompt_tokens": sum(int(x.get("prompt_tokens", 0)) for x in rows),
        "completion_tokens": sum(int(x.get("completion_tokens", 0)) for x in rows),
        "total_tokens": sum(int(x.get("total_tokens", 0)) for x in rows),
    }
arms = {}
for name, code in zip(names, codes, strict=True):
    score = read(root / name / "SCORE.json")
    token_usage = usage(name)
    hits = int((score or {}).get("query_top2", 0))
    task_count = int((score or {}).get("task_count", 0))
    complete_tasks = int((score or {}).get("complete_tasks", 0))
    arms[name] = {
        "returncode": code, "score": score, "tokens": token_usage,
        "score_summary": {
            "task_count": task_count,
            "returned_tasks": complete_tasks,
            "failed_or_unreturned_tasks": max(0, task_count - complete_tasks),
            "exact_top1_outputs": int((score or {}).get("query_top1", 0)),
            "exact_top2_outputs": hits,
            "official_top1_points": (score or {}).get("official_top1_points"),
            "official_top2_points": (score or {}).get("official_top2_points"),
        },
        "records_sha256": sha(root / name / "records.json"),
        "score_sha256": sha(root / name / "SCORE.json"),
        "correct_outputs_per_shared_startup_cleanup_hour": hits * 3600 / max(1, finished - started),
        "official_top2_points_per_shared_startup_cleanup_hour": (
            float((score or {}).get("official_top2_points") or 0.0)
            * 3600 / max(1, finished - started)
        ),
    }
result = {
    "schema": "arc2-rlvr-harness-checkpoint-dev8-result-v3",
    "status": "complete" if all(code == 0 for code in codes) and all(x["score"] for x in arms.values()) else "arm_failure",
    "started_unix": started, "finished_unix": finished,
    "shared_startup_to_cleanup_seconds": finished - started,
    "panel": read(root / "PANEL.json"), "plan": read(root / "PLAN.json"), "arms": arms,
    "query_labels_visible_to_generation": False,
    "promotion_gate_passed": False,
    "promotion_note": "Host audit and uncertainty analysis required before any promotion decision",
}
(root / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
(root / "TERMINAL").write_text(str(finished) + "\n")
print(json.dumps(result, indent=2))
PY

exit "$(( returncodes[0] != 0 || returncodes[1] != 0 || returncodes[2] != 0 || returncodes[3] != 0 ))"
