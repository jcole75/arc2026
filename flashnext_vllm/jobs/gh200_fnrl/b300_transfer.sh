#!/bin/bash
# Move the keep192 FN RL run from the GH200 to a B300 (2026-10-30, Jack: "always prefer direct transfer from the gh200").
# Runs ON the GH200 and pushes straight to the B300 with rsync over ssh (key ~/.ssh/id_ed25519_b300; the B300 must authorize
# its .pub). Nothing goes through the office machine. The GH200 is aarch64 and the B300 is x86_64, so the training image is
# rebuilt there from flashnext_vllm/router_kd/gh200/Dockerfile (vllm-openai v0.30.0 + fla 0.5.2 + transformers 5.18.0).
# usage (on the GH200):
#   bash b300_transfer.sh serve ubuntu@B300 [/dest/root]  # first: staged code (incl. q71_b300.sh) + the 31 GB keep192 prune,
#                                                          # then on the B300: bash $R/q71_b300.sh smoke  (must print SMOKE OK)
#   bash b300_transfer.sh images ubuntu@GB300            # aarch64 targets only (GB300, 10-30): the GH200's vllm-openai:v0.30.0 and
#                                                          # arc/moeprune-train:v1 images (22 GB each) via docker save | ssh docker load
#   bash b300_transfer.sh pre  ubuntu@B300 [/dest/root]   # while RL still runs: the 121 GB hybrid + adapters (no optimizer)
#   bash b300_transfer.sh final ubuntu@B300 [/dest/root]  # after RL stops between steps: latest step's adapter+optimizer, state, logs
# dest layout mirrors the GH200's: $D/arc2026-drm/{models,runs/<run>} and $D/arc2026-staged/fnrl_20261025, so the q71 paths only
# need A= and R= changed.
set -eu
MODE=${1:?images|serve|pre|final}; DST=${2:?user@host}; D=${3:-/home/ubuntu}
A=/lambda/nfs/east-3/arc2026-drm; R=/home/ubuntu/arc2026-staged/fnrl_20261025; RUN=${RUN:-fnrl_k192_from33_20261030}
SSH="ssh -i $HOME/.ssh/id_ed25519_b300 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
RS="rsync -a --partial --inplace --info=progress2,stats1 -e"
$SSH $DST "mkdir -p $D/arc2026-drm/models $D/arc2026-drm/runs/$RUN/rl $D/arc2026-staged" </dev/null
latest=$(ls -d $A/runs/$RUN/rl/adapter_step* | sed 's/.*adapter_step//' | sort -n | tail -1)
echo "$(date '+%F %T') $MODE -> $DST:$D (latest adapter step $latest)"
if [ "$MODE" = images ]; then
  [ "$($SSH $DST uname -m </dev/null)" = aarch64 ] || { echo "target is not aarch64: let q71_b300.sh smoke pull/build instead"; exit 2; }
  z=cat; uz=cat; $SSH $DST "command -v zstd" </dev/null >/dev/null && { z="zstd -T8 -3"; uz="zstd -d"; }   # plain tar without zstd there
  for img in vllm/vllm-openai:v0.30.0 arc/moeprune-train:v1; do
    sudo -n docker save $img | $z | $SSH $DST "$uz | sudo -n docker load"; done
elif [ "$MODE" = serve ]; then
  $RS "$SSH" $R/ $DST:$D/arc2026-staged/fnrl_20261025/
  $RS "$SSH" $A/models/albucino-keep192-reapsum-tau/ $DST:$D/arc2026-drm/models/albucino-keep192-reapsum-tau/   # what vLLM serves
elif [ "$MODE" = pre ]; then
  $RS "$SSH" $R/ $DST:$D/arc2026-staged/fnrl_20261025/
  # the 121 GB unpruned hybrid is the trainer's --config/--dense and the prune source
  $RS "$SSH" $A/models/albucino-w4a16-fp8ple-c6af9fee/ $DST:$D/arc2026-drm/models/albucino-w4a16-fp8ple-c6af9fee/
  $RS "$SSH" --exclude optimizer.pt --exclude 'merged_step*' $A/runs/$RUN/rl/ $DST:$D/arc2026-drm/runs/$RUN/rl/
elif [ "$MODE" = final ]; then
  # adapters + groups + logs + autotune state, the latest step's optimizer, and the latest merged weights (the sync target)
  $RS "$SSH" --exclude optimizer.pt --exclude 'merged_step*' $A/runs/$RUN/ $DST:$D/arc2026-drm/runs/$RUN/
  $RS "$SSH" $A/runs/$RUN/rl/adapter_step$latest/ $DST:$D/arc2026-drm/runs/$RUN/rl/adapter_step$latest/
  $RS "$SSH" $A/runs/$RUN/rl/merged_step$latest.safetensors $DST:$D/arc2026-drm/runs/$RUN/rl/
  $SSH $DST "cd $D/arc2026-drm/runs/$RUN/rl/adapter_step$latest && ls -la optimizer.pt adapter.safetensors" </dev/null
else
  echo "mode must be images, serve, pre or final"; exit 2
fi
echo "$(date '+%F %T') $MODE done"
