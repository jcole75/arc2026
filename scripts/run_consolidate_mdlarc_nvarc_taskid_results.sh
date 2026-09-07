#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

REMOTE=ubuntu@192.222.56.189
MDL_REMOTE=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902
NV_REMOTE=/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903
LOCAL_BASE=/media/jcole75/Acer/arc2026-models/nvarc/task_aug_embedding_ttt_20260903
FIXED="${LOCAL_BASE}/batch_frontier5_e64_v4_r16/verification.json"
UPDATE="${LOCAL_BASE}/batch_frontier5_u64_v4_r16/verification.json"
ID_STOP_ROOT="${LOCAL_BASE}/id_stop_frontier5_s64_v4_r16"
SHARED_ID_ROOT="${LOCAL_BASE}/shared_id_lr_stop_frontier5_s64_v4_db64_r16"
SHARED_ID_AIRV128_ROOT="${LOCAL_BASE}/shared_id_lr_stop_frontier5_s64_v128_db64_r16"
GROUPWISE_INITIAL_ROOT="${LOCAL_BASE}/groupwise_frontier10_g1_2_5_10_s64_v4_r16"
GROUPWISE_SINGLE_ROOT="${LOCAL_BASE}/groupwise_single_example_frontier10_g1_2_5_10_s64_v4_r16"
GROUP2_LORA_ROOT="${LOCAL_BASE}/group2_lora_lr_sweep10_s64_v4_r16"
GROUP5_LORA_ROOT="${LOCAL_BASE}/group5_lora_lr_sweep10_s64_v4_r16"
GROUP10_LORA_ROOT="${LOCAL_BASE}/group10_lora_lr_sweep10_s64_v4_r16"
GROUPWISE_CONFIRM_ROOT="${LOCAL_BASE}/groupwise_confirmation10_s64_v4_r16"
HORIZON_ROOT="${LOCAL_BASE}/group10_total_horizon_frontier10_v4_r16"
HORIZON_CONFIRM_ROOT="${LOCAL_BASE}/group10_horizon_confirmation10_v4_r16"
GROUPWISE_SHARED_AIRV128_ROOT="${LOCAL_BASE}/groupwise_shared_airv128_disjoint10_id64_noid64_128_tv4_v128_db64_r16"
FRESH_SHARED_ROOT="${LOCAL_BASE}/groupwise_shared_airv128_fresh31_40_selected_v128_db64_r16"
DECODE="${LOCAL_BASE}/inputonly_decode_frontier3_v128/verification.json"
ZERO_SUPPORT_ROOT="${LOCAL_BASE}/zero_support_baseline5"
ZERO_SUPPORT="${ZERO_SUPPORT_ROOT}/verification/final_verification.json"
VISIBLE_OVERLAP_ROOT="${LOCAL_BASE}/full_visible_overlap_audit_tasks31_60"
VISIBLE_OVERLAP="${VISIBLE_OVERLAP_ROOT}/audit.json"
ARC2_OVERLAP_ROOT="${LOCAL_BASE}/full_visible_overlap_audit_arc2_holdout30"
ARC2_OVERLAP="${ARC2_OVERLAP_ROOT}/audit.json"
BASE_PROVENANCE=/home/jcole75/arc2026/docs/experiments/nvarc_qwen2b_step17800_provenance_audit_20260903.json
CHECKPOINT_SUMMARY=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/summary.json
CHECKPOINT_TTT1000=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/runs/epoch400_holdout30_ttt1000_airv128/verification.json
CHECKPOINT_TTT1000_E500=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/runs/epoch500_holdout30_ttt1000_airv128/verification.json
CHECKPOINT_TTT1000_E500_FIRST10=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/runs/epoch500_first10_ttt1000_airv128/verification.json
TASK_RNG_PROBE=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/task_rng_replay_probe_epoch400/verification.json
HIGH_FIDELITY=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/high_fidelity_progression/verification.json
MIDPOINT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/epoch550_midpoint/verification.json
TASK_EMBED_LR1E4=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/diagnostics/epoch500_task_embedding_only_ttt1000_airv128/verification.json
TASK_EMBED_LR1E3=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/diagnostics/epoch500_task_embedding_only_ttt1000_lr1e3_airv128/verification.json
OUTPUT="${LOCAL_BASE}/consolidated_verified"
REMOTE_RECEIPTS="${OUTPUT}/remote_receipts"
PYTHON=/home/jcole75/arc2026/.venv/bin/python3

mkdir -p "${OUTPUT}"
exec >> "${OUTPUT}/driver.log" 2>&1

local_required=(
  "${LOCAL_BASE}/batch_frontier5_e64_v4_r16/VERIFY_COMPLETE"
  "${LOCAL_BASE}/batch_frontier5_u64_v4_r16/VERIFY_COMPLETE"
  "${ID_STOP_ROOT}/VERIFY_COMPLETE"
  "${SHARED_ID_ROOT}/VERIFY_COMPLETE"
  "${SHARED_ID_AIRV128_ROOT}/VERIFY_COMPLETE"
  "${GROUPWISE_INITIAL_ROOT}/VERIFY_COMPLETE"
  "${GROUPWISE_SINGLE_ROOT}/VERIFY_COMPLETE"
  "${GROUP2_LORA_ROOT}/VERIFY_COMPLETE"
  "${GROUP5_LORA_ROOT}/VERIFY_COMPLETE"
  "${GROUP10_LORA_ROOT}/VERIFY_COMPLETE"
  "${GROUPWISE_CONFIRM_ROOT}/VERIFY_COMPLETE"
  "${HORIZON_ROOT}/VERIFY_COMPLETE"
  "${HORIZON_CONFIRM_ROOT}/VERIFY_COMPLETE"
  "${GROUPWISE_SHARED_AIRV128_ROOT}/VERIFY_COMPLETE"
  "${LOCAL_BASE}/inputonly_decode_frontier3_v128/VERIFY_COMPLETE"
  "${ZERO_SUPPORT_ROOT}/verification/VERIFY_COMPLETE"
  "${VISIBLE_OVERLAP_ROOT}/AUDIT_COMPLETE"
  "${ARC2_OVERLAP_ROOT}/AUDIT_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/runs/epoch400_holdout30_ttt1000_airv128/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/runs/epoch500_holdout30_ttt1000_airv128/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/runs/epoch500_first10_ttt1000_airv128/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/task_rng_replay_probe_epoch400/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/high_fidelity_progression/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/epoch550_midpoint/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/diagnostics/epoch500_task_embedding_only_ttt1000_airv128/VERIFY_COMPLETE"
  "/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903/diagnostics/epoch500_task_embedding_only_ttt1000_lr1e3_airv128/VERIFY_COMPLETE"
)
for marker in "${local_required[@]}"; do
  while [[ ! -f "${marker}" ]]; do
    sleep 60
  done
done

while [[ ! -f "${FRESH_SHARED_ROOT}/VERIFY_COMPLETE" && ! -f "${FRESH_SHARED_ROOT}/NOT_SELECTED" ]]; do
  sleep 60
done
[[ -f "${FRESH_SHARED_ROOT}/selection_decision.json" ]]

while ! ssh -o BatchMode=yes "${REMOTE}" test -f "${MDL_REMOTE}/verification/VERIFY_COMPLETE"; do
  sleep 60
done
while ! ssh -o BatchMode=yes "${REMOTE}" "compgen -G '${NV_REMOTE}/runs/long_continue_b*_s5000_all32/verification/VERIFY_COMPLETE' >/dev/null"; do
  sleep 60
done

mkdir -p "${REMOTE_RECEIPTS}"
mdl_verification="${REMOTE_RECEIPTS}/mdl_final_verification.json"
memory_analysis="${REMOTE_RECEIPTS}/memory_analysis.json"
lr_analysis="${REMOTE_RECEIPTS}/lr_analysis.json"
short_verification="${REMOTE_RECEIPTS}/short_final_verification.json"
long_verification="${REMOTE_RECEIPTS}/long_final_verification.json"

rsync -a "${REMOTE}:${MDL_REMOTE}/verification/final_verification.json" "${mdl_verification}"
memory_remote="${NV_REMOTE}/runs/memory_frontier_first24/analysis.json"
lr_remote="$(ssh -o BatchMode=yes "${REMOTE}" "find '${NV_REMOTE}/runs' -maxdepth 2 -path '*/lr_frontier_b*_s100_first24/analysis.json' -type f | sort | tail -n1")"
short_remote="$(ssh -o BatchMode=yes "${REMOTE}" "find '${NV_REMOTE}/runs' -maxdepth 3 -path '*/short_gate_b*_s500/verification/final_verification.json' -type f | sort | tail -n1")"
long_remote="$(ssh -o BatchMode=yes "${REMOTE}" "find '${NV_REMOTE}/runs' -maxdepth 3 -path '*/long_continue_b*_s5000_all32/verification/final_verification.json' -type f | sort | tail -n1")"
for value in "${memory_remote}" "${lr_remote}" "${short_remote}" "${long_remote}"; do
  if [[ -z "${value}" ]]; then
    echo "Missing remote verification receipt after terminal marker" >&2
    exit 2
  fi
done
rsync -a "${REMOTE}:${memory_remote}" "${memory_analysis}"
rsync -a "${REMOTE}:${lr_remote}" "${lr_analysis}"
rsync -a "${REMOTE}:${short_remote}" "${short_verification}"
rsync -a "${REMOTE}:${long_remote}" "${long_verification}"

fresh_args=(
  --fresh-selection-decision "${FRESH_SHARED_ROOT}/selection_decision.json"
)
if [[ -f "${FRESH_SHARED_ROOT}/VERIFY_COMPLETE" ]]; then
  fresh_args+=(--fresh-verification "${FRESH_SHARED_ROOT}/verification.json")
fi

"${PYTHON}" scripts/consolidate_mdlarc_nvarc_taskid_results.py \
  --mdl-verification "${mdl_verification}" \
  --fixed-verification "${FIXED}" \
  --update-verification "${UPDATE}" \
  --id-stop-verification "${ID_STOP_ROOT}/verification.json" \
  --id-stop-selection "${ID_STOP_ROOT}/selection.json" \
  --shared-id-frontier-verification "${SHARED_ID_ROOT}/verification.json" \
  --shared-id-airv128-verification "${SHARED_ID_AIRV128_ROOT}/verification.json" \
  --groupwise-initial-verification "${GROUPWISE_INITIAL_ROOT}/verification.json" \
  --groupwise-single-verification "${GROUPWISE_SINGLE_ROOT}/verification.json" \
  --group2-lora-verification "${GROUP2_LORA_ROOT}/verification.json" \
  --group5-lora-verification "${GROUP5_LORA_ROOT}/verification.json" \
  --group10-lora-verification "${GROUP10_LORA_ROOT}/verification.json" \
  --groupwise-confirmation-verification "${GROUPWISE_CONFIRM_ROOT}/verification.json" \
  --horizon-verification "${HORIZON_ROOT}/verification.json" \
  --horizon-confirmation-verification "${HORIZON_CONFIRM_ROOT}/verification.json" \
  --groupwise-shared-airv128-verification "${GROUPWISE_SHARED_AIRV128_ROOT}/verification.json" \
  "${fresh_args[@]}" \
  --decode-verification "${DECODE}" \
  --zero-support-verification "${ZERO_SUPPORT}" \
  --visible-overlap-audit "${VISIBLE_OVERLAP}" \
  --arc2-overlap-audit "${ARC2_OVERLAP}" \
  --base-provenance-audit "${BASE_PROVENANCE}" \
  --checkpoint-summary "${CHECKPOINT_SUMMARY}" \
  --checkpoint-ttt1000-verification "${CHECKPOINT_TTT1000}" \
  --checkpoint-ttt1000-epoch500-verification "${CHECKPOINT_TTT1000_E500}" \
  --checkpoint-ttt1000-epoch500-first10-verification "${CHECKPOINT_TTT1000_E500_FIRST10}" \
  --task-rng-probe "${TASK_RNG_PROBE}" \
  --high-fidelity-progression "${HIGH_FIDELITY}" \
  --midpoint-progression "${MIDPOINT}" \
  --task-embedding-lr1e4-verification "${TASK_EMBED_LR1E4}" \
  --task-embedding-lr1e3-verification "${TASK_EMBED_LR1E3}" \
  --memory-analysis "${memory_analysis}" \
  --lr-analysis "${lr_analysis}" \
  --short-verification "${short_verification}" \
  --long-verification "${long_verification}" \
  --output-root "${OUTPUT}"

echo "Consolidated verified report complete at $(date --iso-8601=seconds)"
