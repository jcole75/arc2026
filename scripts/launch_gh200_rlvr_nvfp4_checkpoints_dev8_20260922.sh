#!/usr/bin/env bash
set -Eeuo pipefail

# Matched task-disjoint NVFP4 evaluation of base and RL checkpoints 12/19/34/48.

WORK=${WORK:-/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_nvfp4_checkpoints_dev8_20260922}
SETUP=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
BUNDLE=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_holdout30_rescue_fixed_20260921/bundle
ADAPTER12=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r16_20260920/work/campaign/update_012/policy_adapter
ADAPTER19=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r17_20260920/work/continuation/campaign/update_019/policy_adapter
ADAPTER34=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r17_20260920/work/continuation/campaign/update_034/policy_adapter
ADAPTER48=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_harness_dense_r22_20260921/work/campaign/update_048/policy_adapter
SOURCE="$BUNDLE/harness"
RLVR="$BUNDLE/rlvr"
PYTHON="$SETUP/venv-lego/bin/python"
MODEL=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
TOKENIZER="$SETUP/reference-tokenizer"
DATA="$SETUP/dataset_official_v1"
PORT=18081

export PATH="$SETUP/venv-lego/bin:/usr/local/bin:/usr/bin:/bin"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$SETUP/cache/hf" VLLM_CACHE_ROOT="$SETUP/cache/vllm"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1

[[ ! -e "$WORK" ]] || { echo "refusing to overwrite $WORK" >&2; exit 72; }
for adapter in "$ADAPTER12" "$ADAPTER19" "$ADAPTER34" "$ADAPTER48"; do
  [[ -f "$adapter/adapter_model.safetensors" ]] || { echo "missing adapter $adapter" >&2; exit 74; }
done

mkdir "$WORK"
exec 9>"$SETUP/gpu.lock"
flock -n 9 || { echo 'GH200 GPU lock is occupied' >&2; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo 'GH200 has an active compute process; refusing to interfere' >&2
  exit 76
fi

container=rlvr-nvfp4-dev8-checkpoints-20260922
runner_pids=()
proxy_pids=()
cleanup() {
  local pid
  for pid in "${runner_pids[@]}" "${proxy_pids[@]}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "${runner_pids[@]}" "${proxy_pids[@]}"; do
    [[ -z "$pid" ]] || wait "$pid" 2>/dev/null || true
  done
  sudo docker rm -f "$container" >/dev/null 2>&1 || true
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

"$PYTHON" - "$WORK" "$MODEL" "$ADAPTER12" "$ADAPTER19" "$ADAPTER34" "$ADAPTER48" <<'PY'
import hashlib, json, pathlib, sys
out, model, *adapters = map(pathlib.Path, sys.argv[1:])
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
checkpoints = {}
for step, adapter in zip((12, 19, 34, 48), adapters, strict=True):
    checkpoints[str(step)] = {
        "adapter": str(adapter),
        "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
    }
plan = {
    "schema": "arc2-rlvr-harness-nvfp4-checkpoint-dev8-plan-v1",
    "status": "prepared_to_start",
    "fixes_from_v1": ["use current usage-capture proxy", "use bounded 1200-second task timeout compatible with 3600-second outer deadline"],
    "fixes_from_v2": ["bind every OpenCode client to canonical qwen38-nvfp4 identity", "route canonical request IDs to per-arm vLLM LoRA IDs at the audited proxy boundary"],
    "comparison": "frozen NVFP4 base and checkpoints 12/19/34/48 concurrently on one NVFP4 vLLM server",
    "base_model": str(model),
    "checkpoints": checkpoints,
    "arms": ["base", "checkpoint_12", "checkpoint_19", "checkpoint_34", "checkpoint_48"],
    "concurrency_per_arm": 3,
    "total_concurrency": 15,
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

image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
sudo mkdir -p /var/cache/arc-qwen38-vllm
sudo docker create --name "$container" --gpus all --ipc=host --network host \
  -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm \
  -v "$MODEL:/models/Qwen3.8-27B-NVFP4:ro" \
  -v "$ADAPTER12:/models/adapter12:ro" -v "$ADAPTER19:/models/adapter19:ro" \
  -v "$ADAPTER34:/models/adapter34:ro" -v "$ADAPTER48:/models/adapter48:ro" \
  "$image" --model /models/Qwen3.8-27B-NVFP4 --host 127.0.0.1 --port "$PORT" \
  --max-model-len 262144 --quantization compressed-tensors \
  --served-model-name qwen38-nvfp4 --kv-cache-memory-bytes 42949672960 \
  --enable-prefix-caching --max-num-batched-tokens 32768 --max-num-seqs 15 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --enable-lora --max-lora-rank 32 --max-loras 4 \
  --lora-modules checkpoint_12=/models/adapter12 checkpoint_19=/models/adapter19 \
                 checkpoint_34=/models/adapter34 checkpoint_48=/models/adapter48 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  >"$WORK/container_id"
sudo docker start "$container" >"$WORK/docker_start.log" 2>&1

ready=0
for _ in $(seq 1 480); do
  [[ $(sudo docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null) == true ]] || {
    sudo docker logs "$container" >"$WORK/server.log" 2>&1 || true
    echo 'vLLM exited during startup' >&2; exit 77;
  }
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$WORK/MODELS.json" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout' >&2; exit 78; }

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
  setsid env ARC_OPENCODE_SAMPLING_SEED=2026092001 \
    ARC_RLVR_SOURCE="$SOURCE" ARC_RLVR_SETUP="$SETUP" \
    "$PYTHON" -u "$RLVR/rlvr_harness_native_entry.py" \
    --single-code-only --airv-mode single --prompt-only-test-inputs --board-encoding digits \
    --disable-runtime-recovery --disable-direct-candidates --rlm-training-context \
    --deadline-seconds 3600 --final-buffer-seconds 60 --task-budget-seconds 1200 \
    --context-size 65536 --output-limit 32768 --opencode-variant xhigh \
    --stop-on-training-pass --detailed-training-feedback --concurrency 3 \
    --autonomous-artifact-contract --solver-tool-first --repeated-observation-guard \
    --max-unmodified-solver-steps 6 --no-write-rescue-timeout inf \
    --no-write-rescue-variant xhigh --no-write-rescue-max-steps 0 \
    --rlm-compaction-policy qwen27_nonthinking_matched \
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
sudo docker logs "$container" >"$WORK/server.log" 2>&1 || true
sudo docker rm -f "$container" >/dev/null 2>&1 || true

for arm in "${arms[@]}"; do
  if [[ -f "$WORK/$arm/records.json" ]]; then
    "$PYTHON" /tmp/independent_rescore_opencode_records.py \
      --records "$WORK/$arm/records.json" \
      --solutions "$DATA/grader/development_solutions.json" \
      --output "$WORK/$arm/SCORE.json"
  fi
done

finished=$(date +%s)
"$PYTHON" - "$WORK" "$started" "$finished" "${returncodes[@]}" <<'PY'
import hashlib, json, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1]); started, finished = map(int, sys.argv[2:4])
codes = list(map(int, sys.argv[4:])); names = ["base", "checkpoint_12", "checkpoint_19", "checkpoint_34", "checkpoint_48"]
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
    "schema": "arc2-rlvr-harness-nvfp4-checkpoint-dev8-result-v1",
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

exit "$(( returncodes[0] != 0 || returncodes[1] != 0 || returncodes[2] != 0 || returncodes[3] != 0 || returncodes[4] != 0 ))"
