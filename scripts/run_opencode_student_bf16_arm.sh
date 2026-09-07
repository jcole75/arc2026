#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?development bundle}
runtime=${2:?verified runtime bundle}
root=${3:?unique arm output root}
replicate=${4:?replicate 0 or 1}
adapter=${5:-}
shared_start=${6:-}
phase=${7:-full}
handoff=${8:-}
[[ "$phase" == full || "$phase" == teacher || "$phase" == escalation_student ]]
panel=development
if [[ -f "$bundle/EVALUATION_PANEL" ]]; then panel=$(cat "$bundle/EVALUATION_PANEL"); fi
[[ "$panel" == development || "$panel" == confirmation ]]
evaluator_args=(--panel "$panel")
if [[ "$phase" == teacher ]]; then evaluator_args+=(--budget-seconds 900 --generation-only); fi
if [[ "$phase" == escalation_student ]]; then evaluator_args+=(--budget-seconds 1200); fi
if [[ -n "$handoff" ]]; then evaluator_args+=(--text-handoff "$handoff"); fi
server=opencode-compact-$(printf '%s' "$root" | sha256sum | cut -c1-12)
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.5-4B-851bf6e8-opencode-student-20260904
tokenizer=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.5-4B-851bf6e8-opencode-student-20260904
image=vllm/vllm-openai:v0.27.1
created=false
cleanup() { rc=$?; trap - EXIT; if [[ "$created" == true ]]; then sudo docker stop --time 30 "$server" > "$root/server_stop.txt" || true; fi; if [[ "$rc" != 0 ]]; then printf 'exit_code=%s\n' "$rc" > "$root/FAILED"; fi; exit "$rc"; }
[[ ! -e "$root" ]]
[[ "$replicate" == 0 || "$replicate" == 1 ]]
mountpoint -q /lambda/nfs/east-3
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
if sudo docker inspect "$server" >/dev/null 2>&1; then echo 'Dedicated arm container already exists; inspect before reuse.' >&2; exit 1; fi
mkdir "$root"
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
started=${shared_start:-$(python3 -c 'import time; print(time.time())')}
printf '%s\n' "$started" > "$root/GLOBAL_STARTED_UNIX"
mounts=(-v "$model:/models/base:ro" -v "$tokenizer:/models/reference-tokenizer:ro")
python3 - "$tokenizer" "$root" <<'PY'
import hashlib,json,sys
from pathlib import Path
p,root=map(Path,sys.argv[1:])
expected={'tokenizer.json':'5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42',
          'tokenizer_config.json':'316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8',
          'chat_template.jinja':'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'}
actual={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in expected}
assert actual==expected,'training/inference tokenizer identity mismatch'
(root/'TOKENIZER_IDENTITY.json').write_text(json.dumps(actual,indent=2)+'\n')
PY
extras=()
served=qwen35-4b-compact-base
if [[ -n "$adapter" ]]; then
  [[ -s "$adapter/adapter_model.safetensors" && -s "$adapter/adapter_config.json" ]]
  sha256sum "$adapter/adapter_model.safetensors" "$adapter/adapter_config.json" > "$root/ADAPTER_SHA256SUMS"
  mounts+=(-v "$adapter:/models/adapter:ro")
  extras+=(--lora-modules compact-adapter=/models/adapter)
  served=compact-adapter
fi
created=true
sudo docker run -d --name "$server" --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  "${mounts[@]}" "$image" --model /models/base --tokenizer /models/reference-tokenizer --served-model-name qwen35-4b-compact-base \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 16384 \
  --max-num-seqs 4 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.88 \
  --language-model-only --enable-prefix-caching --enable-lora --max-lora-rank 16 \
  --override-generation-config '{"eos_token_id":[248046,248044],"pad_token_id":248044}' --max-loras 1 "${extras[@]}" > "$root/container_id.txt"
sudo docker inspect "$server" > "$root/container_inspect.json"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
  [[ "$(sudo docker inspect --format '{{.State.Running}}' "$server")" == true ]]
  sleep 5
done
[[ "$ready" == true ]]
curl -fsS http://127.0.0.1:8000/v1/models > "$root/served_models.json"
timeout --signal=TERM --kill-after=30 3600 /lambda/nfs/east-3/arc2026-drm/venv/bin/python -u \
  "$bundle/run_opencode_compact_policy.py" --challenges "$bundle/challenges.json" \
  --split "$bundle/split_manifest.json" --runtime-bundle "$runtime" --output "$root/evaluation" \
  --model "$served" --started-unix "$started" --replicate "$replicate" "${evaluator_args[@]}" > "$root/evaluator.log" 2>&1
sudo docker logs "$server" > "$root/server.log" 2>&1
