#!/bin/bash
# Docker stand-in for hosts that are themselves containers (vast.ai offers without VMs; Lattice 31-Oct B300 practice).
# Run the kit INSIDE the vllm/vllm-openai:v0.30.0 image with DOCKER="bash nodocker.sh": "containers" become process groups.
#   run [-d] [--rm] [--name N] [--gpus device=G] [-e K=V|-e K] [-w DIR] [--entrypoint E] IMAGE ARGS...  (-v/--ipc/--network ignored)
#   ps -q -f name=N | logs N | rm -f N... | kill N | info | pull | image inspect IMG | build -t IMG DIR
# The trainer image (arc/moeprune-train:v1 = the same base + fla 0.5.2 + transformers 5.18.0) is a venv with system site packages
# at $ND_VENV, so vLLM keeps its own transformers.
ND=${ND_DIR:-/var/tmp/nodocker}; ND_VENV=${ND_VENV:-/opt/trainvenv}; IMG_T=arc/moeprune-train:v1
mkdir -p $ND
alive() { [ -f $ND/$1.pid ] && kill -0 $(cat $ND/$1.pid) 2>/dev/null; }
stop() { alive $1 && { kill -TERM -- -$(cat $ND/$1.pid) 2>/dev/null; sleep 3; kill -KILL -- -$(cat $ND/$1.pid) 2>/dev/null; }; rm -f $ND/$1.pid; }
cmd=$1; shift
case $cmd in
  info|pull) exit 0;;
  image) [ "$1" = inspect ] || exit 1; [ "$2" != $IMG_T ] || [ -x $ND_VENV/bin/python ];;
  build)
    python3 -m venv --system-site-packages $ND_VENV && $ND_VENV/bin/pip install -q --no-cache-dir --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 \
      && $ND_VENV/bin/pip install -q --no-cache-dir transformers==5.18.0 \
      && $ND_VENV/bin/python -c "import fla, torch, transformers; from transformers.models.qwen4_exp import modeling_qwen4_exp; print('fla', fla.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)";;
  ps) while [ $# -gt 0 ]; do case $1 in -f) n=${2#name=}; shift 2;; *) shift;; esac; done; alive $n && cat $ND/$n.pid; exit 0;;
  logs) cat $ND/$1.log 2>/dev/null;;
  rm) for n in "$@"; do [ "$n" = -f ] || stop $n; done; exit 0;;
  kill) for n in "$@"; do stop $n; done;;
  run)
    det=0; name=; wd=; ep=; envs=()
    while [ $# -gt 0 ]; do case $1 in
      -d) det=1; shift;; --rm) shift;;
      --name) name=$2; shift 2;; --gpus) envs+=("CUDA_VISIBLE_DEVICES=${2#device=}"); shift 2;;
      -e) [[ $2 == *=* ]] && envs+=("$2") || envs+=("$2=${!2}"); shift 2;;
      -w) wd=$2; shift 2;; --entrypoint) ep=$2; shift 2;;
      -v|--ipc|--network) shift 2;; --ipc=*|--network=*) shift;;
      -*) echo "nodocker: unsupported option $1" >&2; exit 2;;
      *) img=$1; shift; break;;
    esac; done
    path=$PATH; [ "$img" = $IMG_T ] && path=$ND_VENV/bin:$PATH
    run_it() { cd ${wd:-$PWD} && exec env PATH=$path "${envs[@]}" ${ep:-} "$@"; }
    if [ $det = 1 ]; then
      ( setsid bash -c "$(declare -f run_it); wd='$wd'; path='$path'; ep='$ep'; envs=($(printf '%q ' "${envs[@]}")); run_it $(printf '%q ' "$@")" \
          > $ND/$name.log 2>&1 & echo $! > $ND/$name.pid )
      sleep 1; cat $ND/$name.pid
    else
      if [ -n "$name" ]; then
        setsid bash -c "$(declare -f run_it); wd='$wd'; path='$path'; ep='$ep'; envs=($(printf '%q ' "${envs[@]}")); run_it $(printf '%q ' "$@")" &
        echo $! > $ND/$name.pid; wait $!; rc=$?; rm -f $ND/$name.pid; exit $rc
      fi
      run_it "$@"
    fi;;
  *) echo "nodocker: unsupported command $cmd" >&2; exit 2;;
esac
