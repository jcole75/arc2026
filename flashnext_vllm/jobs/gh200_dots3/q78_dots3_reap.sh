#!/bin/bash
# dots3 REAP capture, fast route (coordinator 10-26 ~10:05): keep192 int4 (~lossless) generates on-policy ARC-2 training traces; the
# unpruned FP8 offload server with the capture plugin (--enforce-eager) only PREFILLS them; reap_score on the GPU; uniform REAP masks
# (arc2-keep-v1 + the GGUF {"<layer>": [ids]} format) at MASK_KS.  usage: MASK_KS="160,128,96" bash q78_dots3_reap.sh
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; SRC=/home/ubuntu/models/dots3-note-prev-fp8
W=/home/ubuntu/runs/dots3_reap; mkdir -p $W/capture $W/masks; NAME=dots3_reap_$(TZ=America/Chicago date +%Y%m%d_%H%M)
PORT=18099; C=arc2-dots3-reap; IMG=vllm/vllm-openai:v0.30.0
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
step() { echo "$(ct) $*" | tee -a $W/steps.txt; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3 REAP: keep192 traces, FP8 prefill capture, reap_score, masks ${MASK_KS:-160,128,96}; container $C port $PORT)" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
CL="sudo -n docker run --rm --network host -v $R:$R:ro -v $W:$W --entrypoint python3 $IMG $R/kl_dots3.py"
serve() {   # serve MODEL_DIR OFFLOAD_GB [capture]
  sudo -n docker rm -f $C >/dev/null 2>&1
  local extra="" envs="" pip="true"
  # our wheel only where the capture needs it (its oom_margin plugin also reserves memory: keep192 + wheel left 0.89 GiB of KV)
  if [ "${3:-}" = capture ]; then extra="--enforce-eager"; pip="pip install -q --no-deps $R/arc2_fnx_plugins-*.whl"
    envs="-e ARC2_FNX_REAP_CAPTURE=$W/capture -e ARC2_FNX_REAP_STRIDE=${STRIDE:-16} -e ARC2_FNX_REAP_MAX=${MAXROWS:-40000}"; fi
  sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 $envs \
    -v $1:/models/m:ro -v $R:$R:ro -v $W:$W --entrypoint bash $IMG -c "$pip && \
    exec python3 -m vllm.entrypoints.openai.api_server --model /models/m --served-model-name dots3 --host 127.0.0.1 --port $PORT \
    --tensor-parallel-size 1 --cpu-offload-gb $2 --max-model-len 65536 --max-num-seqs 16 --gpu-memory-utilization 0.85 \
    --max-num-batched-tokens 4096 --reasoning-parser qwen3 --limit-mm-per-prompt '{\"image\":0,\"video\":0,\"audio\":0}' $extra" > $W/docker_run.out 2>&1
  T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 3000 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $W/serve_fail_$(basename $1).log 2>&1; return 1; fi; done
  step "served $(basename $1) offload $2 ${3:-} in $(( $(date +%s) - T0 )) s"
}
stop() { sudo -n docker logs $C > $W/server_$1.log 2>&1; sudo -n docker stop -t 180 $C >/dev/null 2>&1; sudo -n docker rm -f $C >/dev/null 2>&1; }
# 1. on-policy traces from keep192 int4
if [ ! -s $W/seqs.json ]; then
  serve /home/ubuntu/models/dots3-keep192-int4 ${OFF192:-55} || { step "serve keep192 FAILED"; exit 1; }
  $CL gen http://127.0.0.1:$PORT dots3 $R/arc-agi-2_training_challenges.json $R/arcprize_system_prompt.txt $R/reap_targets.json \
    $W/seqs.json --n ${NSEQ:-60} --max-tokens 16384 --concurrency ${GEN_CONC:-12} --deadline $(( ${GEN_MIN:-45} * 60 )) > $W/gen.log 2>&1
  step "gen: $(tail -1 $W/gen.log | cut -c1-300)"
  stop keep192
fi
claimed && exit 75
# 2. FP8 teacher prefills them with the capture plugin on
if [ ! -f $W/capture/progress.json ] || [ ! -s $W/prefill.log ]; then
  serve $SRC ${OFFLOAD_T:-215} capture || { step "serve FP8 capture FAILED"; exit 1; }
  sudo -n docker logs $C 2>&1 | grep -i "REAP capture" | tail -1 | tee -a $W/steps.txt
  $CL prefill http://127.0.0.1:$PORT dots3 $W/seqs.json --concurrency 4 > $W/prefill.log 2>&1
  step "prefill: $(tail -1 $W/prefill.log | cut -c1-300)"
  # the teacher log-probs on these traces (for the REAP-mask rungs, q79) while the FP8 server is up anyway
  $CL score http://127.0.0.1:$PORT dots3 $W/seqs.json $W/teacher.json > $W/teacher_score.log 2>&1
  step "teacher score: $(tail -1 $W/teacher_score.log | cut -c1-200)"
  stop fp8capture   # docker stop lets the plugin's atexit flush the last chunks
  step "capture: $(ls $W/capture | wc -l) files, $(du -sh $W/capture | cut -f1), progress $(cat $W/capture/progress.json 2>/dev/null | cut -c1-200)"
fi
claimed && exit 75
# 3. REAP scores (FP8 block dequant) on the GPU, then uniform masks
if [ ! -s $W/reap/reap_stats.json ]; then
  sudo -n docker run --rm --gpus all --ipc=host -v $SRC:$SRC:ro -v $R:$R:ro -v $W:$W --entrypoint python3 $IMG \
    $R/reap_score.py --model $SRC --capture $W/capture --out $W/reap --device cuda > $W/reap_score.log 2>&1
  step "reap_score rc=$? $(tail -2 $W/reap_score.log | head -1 | cut -c1-200)"
fi
python3 $R/make_reap_masks.py $W/reap/reap_stats.json --keep ${MASK_KS:-160,128,96} --out $W/masks --align 1 --min-keep 8 \
  --criteria reapsum,reap,mass > $W/masks.log 2>&1 || { step "masks FAILED"; tail -3 $W/masks.log; exit 1; }
python3 - $W/masks <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
for f in sorted(d.glob("keep*_uniform.json")):   # GGUF pruner format: {"<layer>": [ids]}
    (d / f.name.replace("_uniform.json", "_uniform.gguf.json")).write_text(json.dumps(json.loads(f.read_text())["keep"]) + "\n")
print(sorted(p.name for p in d.glob("*.json")))
PY
step "masks: $(ls $W/masks | tr '\n' ' ')"
