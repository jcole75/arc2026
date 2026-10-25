#!/bin/bash
# arc2-jobs box job (2026-10-22, moeprune step 1b/2): held-out KL ladder of keep masks vs the unpruned served Flash-Next (Albucino
# W4A16 + FP8 PLE), plus the teacher top-64 cache for router KD.  ARC-3's router_kd loop (copied read-only, fdce97c, adapted for
# Albucino) in ARC-3's image recipe: vllm 0.30's torch/Triton + transformers 5.18.0 + fla 0.5.2 (no deps).
# Inputs (/kaggle/input/job): src/scripts/router_kd, examples/ (arc2_examples.py from fnx_reap traces), masks/*.json.
# Env: TEACHER_BUDGET_MIN (train-split teacher cache, default 45), MAX_HELD_TOKENS (600000), KERNELS (torch_segmented), LADDER=1.
# Outputs (/kaggle/working): ladder/{ladder.json,teacher_session.jsonl}, teacher/ (top-64 cache), env/.
set -u
J=/kaggle/input/job; W=/kaggle/working; M=/tmp/kd/model; V=/tmp/kd/venv
mkdir -p $W/env $W/ladder /tmp/kd
# every memory-mapped tensor holds a file descriptor (np.memmap dups it); Albucino has 222k tensors
ulimit -n $(ulimit -Hn) 2>/dev/null; echo "nofile soft $(ulimit -n) hard $(ulimit -Hn)" > $W/env/ulimit.txt
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
echo "$(ct) start" >> $W/steps.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $W/env/gpu.txt
free -g | tee $W/env/free.txt; df -h /tmp | tee -a $W/env/free.txt
if [ ! -x $V/bin/python ]; then
  python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --break-system-packages uv
  python3 -m uv venv -q --seed --python /usr/bin/python3 $V || exit 11
  python3 -m uv pip install -q --python $V/bin/python vllm==0.30.0 huggingface_hub hf_transfer wrapt > $W/env/pip.log 2>&1 || exit 12
  python3 -m uv pip install -q --python $V/bin/python --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 >> $W/env/pip.log 2>&1 || exit 12
  python3 -m uv pip install -q --python $V/bin/python transformers==5.18.0 jinja2 >> $W/env/pip.log 2>&1 || exit 12
fi
$V/bin/python -m pip freeze > $W/env/pip_freeze.txt 2>/dev/null
$V/bin/python -c "import torch, transformers, fla; from transformers.models.qwen4_exp import modeling_qwen4_exp; print('torch', torch.__version__, 'transformers', transformers.__version__, 'fla', fla.__version__)" | tee $W/env/versions.txt || exit 13
echo "$(ct) env ok" >> $W/steps.txt
if [ ! -f $M/.complete ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 $V/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE', revision='c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da', local_dir='$M',
                  allow_patterns=['model-*.safetensors', '*.json', '*.jinja', '*.txt'])" > $W/env/download.log 2>&1 || exit 14
  touch $M/.complete
fi
echo "$(ct) model ok $(du -sh $M | cut -f1)" >> $W/steps.txt
# bulk W4 expert path vs the reference loop at the real shapes (ARC-3 kd_run.sh): grouped_mm, else per-expert segments, else the loop
PYK="env PYTHONPATH=$J/src PYTHONDONTWRITEBYTECODE=1 $V/bin/python -u -m"
export ROUTER_KD_EXPERT_PATH=bulk ROUTER_KD_GEMM=auto
if ! (cd $J/src && $PYK scripts.router_kd.bench_experts --device cuda --experts 384 --tokens 8192 --gemm auto --check --out $W/env/bench_experts.json > $W/env/bench_experts.log 2>&1); then
  if (cd $J/src && $PYK scripts.router_kd.bench_experts --device cuda --experts 384 --tokens 8192 --gemm segments --check --out $W/env/bench_segments.json > $W/env/bench_segments.log 2>&1); then
    export ROUTER_KD_GEMM=segments
  else
    export ROUTER_KD_EXPERT_PATH=loop
  fi
fi
echo "$(ct) expert path $ROUTER_KD_EXPERT_PATH gemm $ROUTER_KD_GEMM" >> $W/steps.txt
if [ "${MODE:-ladder}" = sft ]; then
  # LoRA SFT (router_kd/sft.py) on the served (optionally pruned: SFT_MASK) model; SFT_PROBE=8192,16384,... measures one fwd+bwd window
  # per length and exits; otherwise trains on examples/ with held CE evals, exports adapter-{best,last} + merged-dense.safetensors
  MASKARG=""; [ -n "${SFT_MASK:-}" ] && MASKARG="--mask $J/masks/$SFT_MASK"
  PROBEARG=""; [ -n "${SFT_PROBE:-}" ] && PROBEARG="--probe $SFT_PROBE"
  cd $J/src && PYTHONPATH=$J/src PYTHONDONTWRITEBYTECODE=1 FLA_FLASH_QLA=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    $V/bin/python -u -m scripts.router_kd.sft --config $M --dense $M --experts dense --device cuda --no-vision \
    --kernels ${KERNELS:-torch_segmented} --examples $J/examples --out $W/sft $MASKARG $PROBEARG \
    --lr ${LR:-1e-5} --epochs ${EPOCHS:-1} --max-window ${SFT_WINDOW:-16384} --targets-per-step ${SFT_TPS:-32768} \
    --budget-min ${SFT_BUDGET_MIN:-120} --max-held-tokens ${MAX_HELD_TOKENS:-600000} ${SFT_EXTRA:-} > $W/sft.log 2>&1
  rc=$?
  echo "$(ct) sft rc=$rc" >> $W/steps.txt
  tail -5 $W/sft.log
  exit $rc
fi
if [ "${MODE:-ladder}" = kd ]; then
  # router KD (logit only, fp32 masters) on KD_MASK against the shipped teacher cache (fnxladder-002), held KL every 10 steps;
  # exports kd/router-override{,-last}/pruned-routers.safetensors (arc2-routers-v1) for fnx_acc FNX_ACC_ROUTERS
  cd $J/src && PYTHONPATH=$J/src PYTHONDONTWRITEBYTECODE=1 FLA_FLASH_QLA=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    $V/bin/python -u -m scripts.router_kd.train --config $M --dense $M --experts dense --device cuda --no-vision \
    --kernels ${KERNELS:-torch_segmented} --examples $J/examples --teacher $J/teacher --mask $J/masks/${KD_MASK:?} \
    --out $W/kd --lr ${LR:-2e-5} --epochs ${EPOCHS:-2} --budget-min ${KD_BUDGET_MIN:-100} --save-every 10 \
    --max-held-tokens ${MAX_HELD_TOKENS:-600000} > $W/kd.log 2>&1
  rc=$?
  echo "$(ct) train rc=$rc" >> $W/steps.txt
  tail -5 $W/kd.log
  exit $rc
fi
MASKS="base375=$J/masks/keep384_jack.json"
for f in $J/masks/keep*_*_*.json; do t=$(basename $f .json); MASKS="$MASKS $t=$f"; done
LADDER_ARGS=""; [ "${LADDER:-1}" = 1 ] || LADDER_ARGS="--skip-ladder"
# LADDER_SKIP_TEACHER=1: the teacher cache ships in the job (make_job.py --teacher; e.g. fnxladder-002's): forward-only ladder
TEACHER_DIR=$W/teacher
if [ "${LADDER_SKIP_TEACHER:-0}" = 1 ]; then LADDER_ARGS="$LADDER_ARGS --skip-teacher"; TEACHER_DIR=$J/teacher; fi
cd $J/src && PYTHONPATH=$J/src PYTHONDONTWRITEBYTECODE=1 FLA_FLASH_QLA=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  $V/bin/python -u -m scripts.router_kd.teacher_session --config $M --dense $M --experts dense --device cuda --no-vision \
  --kernels ${KERNELS:-torch_segmented} --examples $J/examples --teacher $TEACHER_DIR --out-dir $W/ladder \
  --teacher-budget-min ${TEACHER_BUDGET_MIN:-45} --masks $MASKS --modes w4 --int3-layers "" \
  --max-held-tokens ${MAX_HELD_TOKENS:-600000} $LADDER_ARGS > $W/ladder/session.log 2>&1
rc=$?
echo "$(ct) teacher_session rc=$rc" >> $W/steps.txt
tail -5 $W/ladder/session.log
exit $rc
