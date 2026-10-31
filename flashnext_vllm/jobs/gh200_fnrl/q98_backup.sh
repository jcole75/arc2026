#!/bin/bash
# 10-30 (Jack: GH200 + /lambda/nfs probably go 10-31): back up the RL runs straight from the GH200 to the box service
# (~/boxjobs.py upload-dir with ~/.arc2jobs/key; never via the office machine).  Adapters (adapter.safetensors/.json +
# groups.jsonl) of the chosen steps, each run's latest optimizer.pt, rl_log.jsonl, autotune_state.json, every RL launch dir's
# steps.txt + gzipped fn_rl.log, the staged scripts/src/masks/base rates.  No merged_*.safetensors (merge_lora_overlay.py rebuilds
# them) and no prunes (prune_experts.py + masks from HF).  Usage: bash q98_backup.sh TAG   -> upload id in ~/runs/backup_ids.txt
set -u
TAG=${1:?tag}; A=/lambda/nfs/east-3/arc2026-drm/runs; R=/home/ubuntu/arc2026-staged/fnrl_20261025; B=/home/ubuntu/bk_$TAG
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
rm -rf $B; mkdir -p $B
run() {   # run() NAME DIR STEPS...  ("all" = every complete adapter_step)
  local n=$1 d=$2; shift 2; local steps="$*"
  [ "$steps" = all ] && steps=$(python3 -c "import json; print(*[json.loads(l)['step'] for l in open('$d/rl_log.jsonl')])" 2>/dev/null)
  mkdir -p $B/$n
  for k in $steps; do [ -f $d/adapter_step$k/adapter.safetensors ] || continue; mkdir -p $B/$n/adapter_step$k
    cp $d/adapter_step$k/adapter.safetensors $d/adapter_step$k/adapter.json $d/adapter_step$k/groups.jsonl $B/$n/adapter_step$k/; done
  # the latest optimizer: of the last step rl_log.jsonl records (written after the step's files, so complete)
  local last=$(tail -1 $d/rl_log.jsonl 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["step"])' 2>/dev/null)
  [ -n "$last" ] && mkdir -p $B/$n/adapter_step$last && cp $d/adapter_step$last/{adapter.safetensors,adapter.json,groups.jsonl,optimizer.pt} $B/$n/adapter_step$last/
  cp $d/rl_log.jsonl $d/autotune_state.json $B/$n/ 2>/dev/null; }
run k192_old_fnrl_check_20261027_0750 $A/fnrl_check_20261027_0750/rl 23 27 30 33 36 39 40
run k192_from33_20261030 $A/fnrl_k192_from33_20261030/rl $(seq 34 47)   # 47 = the 10-31 entry
run k256_reap_20261030 $A/fnrl_k256_20261030/rl all   # every step rl_log.jsonl records
[ -d $A/fnrl_k192_passk_20261031/rl ] && run k192_passk_20261031 $A/fnrl_k192_passk_20261031/rl $(seq 41 300)   # overnight lines (10-31)
[ -d $A/fnrl_k256p_20261031/rl ] && run k256p_20261031 $A/fnrl_k256p_20261031/rl all
[ -d $A/../evals ] && { mkdir -p $B/evals; rsync -a --exclude "merged.safetensors*" --exclude traces $A/../evals/ $B/evals/; }   # GH200 judge runs
[ -d $A/soup_20261031 ] && { mkdir -p $B/soup; cp -r $A/soup_20261031/return_1031_0757 $B/soup/; cp $A/soup_20261031/up/merged_soup4.safetensors $B/soup/ 2>/dev/null; }   # soup inputs + the averaged overlay
[ -d $A/b300_20261031 ] && { mkdir -p $B/b300; cp -r $A/b300_20261031/. $B/b300/; }   # B300 lease returns (pack tars, judge summaries)
[ -d /home/ubuntu/rl_screen_20261030/pool_out ] && { mkdir -p $B/screen; cp /home/ubuntu/rl_screen_20261030/{pool_out/*.json,base_rates_screen2.json,stage1_records.jsonl,stage2_records.jsonl,q100.txt} $B/screen/ 2>/dev/null; }
mkdir -p $B/launch_dirs; for d in $A/fnrl_check_2026102[5-9]_* $A/fnrl_check_20261030_*; do n=$(basename $d); mkdir -p $B/launch_dirs/$n
  cp $d/steps.txt $d/rl_check_tolerant/rl_check.json $B/launch_dirs/$n/ 2>/dev/null; [ -f $d/fn_rl.log ] && gzip -c $d/fn_rl.log > $B/launch_dirs/$n/fn_rl.log.gz; done
mkdir -p $B/staged; cp $R/*.sh $R/*.json $B/staged/ 2>/dev/null; cp -r $R/masks $B/staged/; mkdir -p $B/staged/router_kd; cp $R/src/scripts/router_kd/*.py $B/staged/router_kd/
cp /home/ubuntu/runs/q9*.txt /home/ubuntu/runs/q71*.txt $B/staged/ 2>/dev/null; cp /home/ubuntu/GH200_SCHEDULE.md $B/staged/
(cd $B && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
[ "${DRY:-0}" = 1 ] && { echo "$TAG staged $(du -sh $B | cut -f1) in $(find $B -type f | wc -l) files (dry run)"; exit 0; }
echo "$(ct) $TAG staged $(du -sh $B | cut -f1) in $(find $B -type f | wc -l) files; uploading" | tee -a /home/ubuntu/runs/backup_ids.txt
cd /home/ubuntu && ARC2JOBS_URL=https://arc2-jobs-api-rjpdrh53ia-uc.a.run.app python3 boxjobs.py upload-dir $B > /home/ubuntu/runs/backup_$TAG.log 2>&1
echo "$(ct) $TAG upload rc=$? $(grep -o '"id": *"[^"]*"\|upload id[^,]*' /home/ubuntu/runs/backup_$TAG.log | tail -1)" | tee -a /home/ubuntu/runs/backup_ids.txt
