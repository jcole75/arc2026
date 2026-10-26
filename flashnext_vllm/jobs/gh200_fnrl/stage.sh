#!/bin/bash
# Stage the FN RL code on the GH200 (2026-10-25): plugin wheels, router_kd (as scripts/router_kd), direct_arm, prompt, eval data,
# the RL pool + holdout list, masks, prune tool, rl_check.  Run locally after flashnext_vllm/jobs/fnx_acc/make_job.py (wheels).
# usage: bash stage.sh POOL.json   (POOL: "task:test" list from the coordinator; never holdout30)
set -eu
H=ubuntu@192.222.56.189; R=/home/ubuntu/arc2026-staged/fnrl_20261025
ROOT=$(cd "$(dirname "$0")/../.." && pwd); REPO=$(dirname "$ROOT"); J=$ROOT/jobs/fnx_acc/_job
T=$(mktemp -d); mkdir -p $T/src/scripts/router_kd $T/masks
cp $ROOT/router_kd/*.py $T/src/scripts/router_kd/; : > $T/src/scripts/__init__.py
cp $J/arc2_fnx_plugins-*.whl $J/arc2_fnx_dptp_entry-*.whl $T/
cp $ROOT/arc2vllm/prune_experts.py $ROOT/arc2vllm/safetensors_raw.py $ROOT/jobs/fnx_acc/rl_check.py $T/
cp $REPO/scripts/direct_arm.py $REPO/scripts/arcprize_system_prompt.txt $T/
cp $REPO/data/arc-agi-2_evaluation_challenges.json $REPO/data/arc-agi-2_evaluation_solutions.json $T/
cp $REPO/data/arc2_holdout30_task_ids.json $T/holdout.json
cp $ROOT/masks/reap_arc2/keep256_reapsum_tau.json $T/masks/
cp "${1:?pool json}" $T/pool.json
[ -n "${2:-}" ] && cp "$2" $T/base_rates.json   # per-output base screen table for the weighted sampler + paired readout
cp $(dirname "$0")/*.sh $T/   # q71 + the resume helpers (rsync --delete would drop them otherwise)
python3 - "$T/pool.json" "$T/holdout.json" <<'PY'
import json, sys
pool = json.load(open(sys.argv[1])); hold = set(json.load(open(sys.argv[2]))["task_ids"])
if isinstance(pool, dict):
    hold |= set(pool.get("heldout_tasks") or [])
    pool = pool["outputs"]
bad = [o for o in pool if str(o).split(":")[0] in hold]
assert not bad, f"pool has holdout tasks: {bad[:5]}"
print(len(pool), "pool outputs, none in holdout30")
PY
ssh $H "mkdir -p $R"
rsync -a --delete --exclude "synth_pool_*" --exclude base_rates.json $T/ $H:$R/   # the coordinator scps synth_pool_* files in directly
rm -rf $T
echo staged to $H:$R
