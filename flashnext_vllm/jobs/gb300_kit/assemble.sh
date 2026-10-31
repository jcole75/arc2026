#!/bin/bash
# Runs ON the GH200 (not part of the kit): build gb300_kit_<step>.tar from the repo's kit files (scp'd to $SRC), the staged RL data
# and the latest saved keep192 step (adapter + optimizer + every groups.jsonl + rl_log + autotune state).  Rerun right before
# handoff to refresh the checkpoint.  usage: bash assemble.sh [SRC=dir with kit.sh/README.md/*.sh]
set -eu
SRC=${1:-/home/ubuntu/gb300_kit_src}; R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm
RUN=$A/runs/fnrl_k192_from33_20261030/rl; OUT=/home/ubuntu/gb300_kit_out
K=${KSTEP:-$(tail -1 $RUN/rl_log.jsonl | python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["step"])')}   # KSTEP: bundle that step
B=$OUT/gb300_kit; rm -rf $B; mkdir -p $B/staged/masks $B/staged/src $B/work/runs/fnrl_k192_from33_20261030/rl $B/out
cp $SRC/kit.sh $SRC/setup.sh $SRC/run.sh $SRC/run_all.sh $SRC/run_dp.sh $SRC/run_async.sh $SRC/monitor.py $SRC/lane_sweep.py $SRC/eval.sh $SRC/stop.sh $SRC/pack.sh $SRC/README.md $B/
cd $R; cp arc-agi-2_evaluation_challenges.json arc-agi-2_evaluation_solutions.json pool.json synth_pool_20261025_challenges.json \
  synth_pool_20261025_solutions.json holdout.json base_rates.json arcprize_system_prompt.txt direct_arm.py rl_check.py prune_experts.py \
  safetensors_raw.py arc2_fnx_plugins-*.whl arc2_fnx_dptp_entry-*.whl autotune_candidates_20261028b.json $B/staged/
cp pool_nvarc.json synth_pool_nvarc_challenges.json synth_pool_nvarc_solutions.json base_rates_nvarc.json $B/staged/ 2>/dev/null || true   # line E, once delivered
cp masks/keep192_reapsum_tau.json $B/staged/masks/; cp $A/models/albucino-keep192-reapsum-tau/PRUNE_RECEIPT.json $B/staged/PRUNE_RECEIPT_gh200.json
J=/home/ubuntu/gb300_kit_src/judge; cp $J/direct_arm_ens.py $J/h_r64_base.txt $J/h_targets_holdout28.json $J/h_variants_h2h_a.json $J/merge_lora_overlay.py $J/h_eos_bias_ids.json $B/staged/   # eval.sh judge
cp masks/keep256_reap.json $B/staged/masks/; cp $A/models/albucino-keep256-reap/PRUNE_RECEIPT.json $B/staged/PRUNE_RECEIPT_k256_gh200.json   # MODEL=k256 lines
rsync -a --exclude __pycache__ --exclude 'test_*' src/ $B/staged/src/
D=$B/work/runs/fnrl_k192_from33_20261030/rl
for g in $RUN/adapter_step*/groups.jsonl; do s=$(basename $(dirname $g)); mkdir -p $D/$s; cp $g $D/$s/; done
cp $RUN/adapter_step$K/{adapter.safetensors,adapter.json,optimizer.pt} $D/adapter_step$K/; cp $RUN/autotune_state.json $D/
python3 -c "import json,sys; [print(l, end='') for l in open('$RUN/rl_log.jsonl') if json.loads(l)['step'] <= $K]" > $D/rl_log.jsonl   # steps 1..K only
for g in $D/adapter_step*; do k=${g##*step}; [ $k -gt $K ] && rm -rf $g; done
echo $K > $B/BASE_STEP
(cd $B && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
tar -C $OUT -cf $OUT/gb300_kit_step$K.tar gb300_kit && echo "built $OUT/gb300_kit_step$K.tar ($(du -h $OUT/gb300_kit_step$K.tar | cut -f1), checkpoint step $K)"
