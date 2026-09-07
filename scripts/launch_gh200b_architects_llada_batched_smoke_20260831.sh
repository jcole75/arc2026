#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${LLADA_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-batched-smoke-20260831}
repo=/home/ubuntu/arc2026
root=${LLADA_ROOT:-$repo/eval_out/architects_llada_batched_smoke_gh200b_20260831}
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
runner=$bundle/scripts/run_architects_llada_holdout.py
scorer=$bundle/scripts/score_architects_llada_holdout.py
load_smoke=$bundle/scripts/smoke_load_architects_llada.py
model=/lambda/nfs/east-3/arc2026-drm/models/Fraser__LLaDA-8B-Recursive-ARC
venv=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv
runtime_overlay=/home/ubuntu/arc2026-runtime/transformers-4.57.0
container=qwen38-nvfp4-opencode-taskgroup-c30
arms=(b1 b4 b8)

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

production_stopped=0
restore_production() {
  [[ "$production_stopped" == 1 ]] || return 0
  if [[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" != true ]]; then
    sudo -n docker start "$container" >/dev/null
  fi
  for _ in $(seq 1 180); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      production_stopped=0
      say 'production vLLM restored'
      return 0
    fi
    sleep 2
  done
  return 1
}

on_exit() {
  local rc=$?
  restore_production || true
  if [[ "$rc" -ne 0 && -d "$root" ]]; then
    printf 'failed_at=%s\nrc=%s\n' "$(date -Is)" "$rc" >"$root/FAILED" 2>/dev/null || true
  fi
  exit "$rc"
}
trap on_exit EXIT

[[ "$(id -un)" == ubuntu ]]
cd "$repo"
[[ ! -e "$root" && -s "$bundle/SHA256SUMS" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$runtime_overlay/SHA256SUMS" | awk '{print $1}')" == cb065b7001e1e7139141c2606521c67fe026f339da25998278aca96233b7b624 ]]
(cd "$runtime_overlay" && sha256sum -c --quiet SHA256SUMS)
[[ "$(stat -c %s "$model/model.safetensors")" == 13960604928 ]]
[[ "$(sha256sum "$model/model.safetensors" | awk '{print $1}')" == 1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0 ]]
[[ "$(sha256sum "$model/config.json" | awk '{print $1}')" == 5ff12df7c802e26c21394f2c9dbb8d73606eda82397a573d5ad453dddb73ead4 ]]
[[ "$(sha256sum "$model/modeling_recursive.py" | awk '{print $1}')" == 8ff69091d768e9cc4f2e6b2fcd2e7670b9847d65158e6ac67044127a6b99741e ]]
[[ "$(sha256sum "$model/tokenizer.json" | awk '{print $1}')" == c92a44d341cdfe70ba0a9dc6331b52d0f5e489bd35d89766885aa7927e52fceb ]]
[[ "$(sha256sum "$model/tokenizer_config.json" | awk '{print $1}')" == e6d0d8ef00eb78cccc942161a1a14759d6384427f3cee65cbee9630c396f10c5 ]]
[[ "$(sha256sum "$challenges" | awk '{print $1}')" == 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c ]]
if pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen|[r]un_architects_llada_holdout.py|[r]un_codet5' | grep -q .; then
  echo 'another evaluator or trainer is active' >&2
  exit 17
fi
[[ "$(sudo -n docker inspect "$container" --format '{{.State.Running}}')" == true ]]
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null

mkdir -p "$root"
printf '%s\n' "$BASHPID" >"$root/evaluator.pid"
date -Is >"$root/STARTED"
sudo -n docker inspect "$container" >"$root/PRESERVED_VLLM_INSPECT.json"
nvidia-smi -q -x >"$root/GPU_BEFORE.xml"
PYTHONPATH="$runtime_overlay" "$venv/bin/python" - <<'PY' >"$root/RUNTIME.json"
import json, huggingface_hub, platform, tokenizers, torch, transformers
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "huggingface_hub": huggingface_hub.__version__, "cuda": torch.version.cuda}, sort_keys=True))
PY

say 'stopping preserved vLLM for the bounded LLaDA smoke'
sudo -n docker stop -t 90 "$container" >/dev/null
production_stopped=1
for _ in $(seq 1 90); do
  if ! pgrep -af '[V]LLM::EngineCore' | grep -q .; then break; fi
  sleep 1
done
! pgrep -af '[V]LLM::EngineCore' | grep -q .

say 'running explicit single-GPU model load smoke'
timeout --signal=TERM --kill-after=60 900 \
  env PYTHONPATH="$runtime_overlay:$bundle" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$load_smoke" \
  --model "$model" --output "$root/LOAD_SMOKE.json" >"$root/load_smoke.log" 2>&1
say 'single-GPU model load smoke passed'

for arm in "${arms[@]}"; do
  plan="$bundle/docs/experiments/architects_llada_batched_smoke_${arm}_gh200b_plan_20260831.json"
  arm_root="$root/$arm"
  mkdir -p "$arm_root"
  cp "$plan" "$arm_root/plan.json"
  say "starting LLaDA ${arm} arm"
  (
    cd "$root"
    timeout --signal=TERM --kill-after=60 1200 \
      env PYTHONPATH="$runtime_overlay:$bundle" CUDA_VISIBLE_DEVICES=0 "$venv/bin/python" -u "$runner" \
      --plan "$plan" --challenges "$challenges" --model "$model" --output-dir "$arm_root"
  ) >"$arm_root/generation.log" 2>&1
  "$venv/bin/python" "$scorer" \
    --submission "$arm_root/submission.json" --solutions "$solutions" \
    --plan "$plan" --output "$arm_root/score.json" >"$arm_root/scorer.log" 2>&1
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw \
    --format=csv,noheader >"$arm_root/GPU_AFTER.csv"
  say "completed LLaDA ${arm} arm"
done

"$venv/bin/python" - "$root" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
arms = {}
for arm in ("b1", "b4", "b8"):
    run = json.loads((root / arm / "run.json").read_text())
    score = json.loads((root / arm / "score.json").read_text())
    metrics = run["metrics"]["architects_llada_runner"]
    if run["status"] != "complete" or metrics["generation_errors"]:
        raise SystemExit(f"{arm} infrastructure-invalid")
    if metrics["completed_request_count"] != metrics["request_count"] or metrics["request_count"] != 8:
        raise SystemExit(f"{arm} request-count mismatch")
    generation = float(metrics["generation_seconds"])
    arms[arm] = {
        "model_load_seconds": metrics["model_load_seconds"],
        "generation_seconds": generation,
        "requests": metrics["request_count"],
        "decoded_requests": metrics["decoded_request_count"],
        "requests_per_second": metrics["request_count"] / generation,
        "recursive_forwards": metrics["recursive_forwards"],
        "recursive_forwards_per_second": metrics["recursive_forwards"] / generation,
        "official_top1_points": score["official_top1_points"],
        "official_top2_points": score["official_top2_points"],
        "exact_top2_task_ids": score["exact_top2_task_ids"],
        "query_hits_top2": score["query_hits_top2"],
        "peak_allocated_bytes": max(batch.get("cuda_peak_allocated_bytes", 0) for batch in metrics["generation_batches"]),
        "peak_reserved_bytes": max(batch.get("cuda_peak_reserved_bytes", 0) for batch in metrics["generation_batches"]),
    }
b1 = arms["b1"]["generation_seconds"]
for arm in ("b4", "b8"):
    arms[arm]["speedup_over_b1"] = b1 / arms[arm]["generation_seconds"]
report = {
    "status": "complete",
    "label_safe": True,
    "arms": arms,
    "best_throughput_arm": max(arms, key=lambda arm: arms[arm]["requests_per_second"]),
    "decode_clean": all(arm["decoded_requests"] == 8 for arm in arms.values()),
    "submission_equal_to_b1": {
        arm: json.loads((root / arm / "submission.json").read_text())
        == json.loads((root / "b1" / "submission.json").read_text())
        for arm in ("b4", "b8")
    },
}
report["quality_gate_pass"] = report["decode_clean"] and max(
    arm["official_top2_points"] for arm in arms.values()
) >= 1.0
(root / "matrix_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
PY

nvidia-smi -q -x >"$root/GPU_AFTER.xml"
touch "$root/COMPLETE"
restore_production
production_stopped=0
say 'LLaDA batched smoke complete and production vLLM restored'
