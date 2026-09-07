#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

REMOTE=ubuntu@192.222.56.189
REMOTE_ROOT=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902
REMOTE_RUN="${REMOTE_ROOT}/runs/long_b192_lr4p15e3_e650_seed42"
ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
REPO="${ROOT}/repo_task_rng"
RUNS="${ROOT}/runs"
CHECKPOINT="${ROOT}/checkpoints/model.epoch550.pt"
RECEIPT="${CHECKPOINT}.sha256"
REMOTE_CHECKPOINT="${REMOTE_RUN}/model.epoch550.pt"
FULL500="${RUNS}/epoch500_holdout30_ttt1000_airv128/VERIFY_COMPLETE"
OUT="${ROOT}/epoch550_midpoint"
PYTHON=/home/jcole75/arc2026/.venv/bin/python3

mkdir -p "${OUT}"
exec >> "${OUT}/driver.log" 2>&1

wait_for_gpu() {
  while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
    sleep 30
  done
}

while [[ ! -f "${FULL500}" ]]; do
  if systemctl --user is-failed --quiet arc-mdlarc-epoch500-full30-ttt1000-airv128-20260903.service; then
    echo "epoch-500 full replay failed before midpoint handoff" >&2
    exit 2
  fi
  sleep 30
done

while ! ssh -o BatchMode=yes "${REMOTE}" test -s "${REMOTE_CHECKPOINT}"; do
  if ssh -o BatchMode=yes "${REMOTE}" test -f "${REMOTE_RUN}/FAILED"; then
    echo "remote mdlARC training failed before epoch 550" >&2
    exit 2
  fi
  if ssh -o BatchMode=yes "${REMOTE}" test -f "${REMOTE_RUN}/COMPLETE"; then
    echo "completed remote run lacks epoch-550 checkpoint" >&2
    exit 2
  fi
  sleep 30
done

local_sha=""
receipt_sha=""
[[ -s "${CHECKPOINT}" ]] && local_sha="$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
[[ -s "${RECEIPT}" ]] && receipt_sha="$(awk '{print $1}' "${RECEIPT}")"
if [[ -z "${local_sha}" || "${local_sha}" != "${receipt_sha}" ]]; then
  while true; do
    remote_before="$(ssh -o BatchMode=yes "${REMOTE}" sha256sum "${REMOTE_CHECKPOINT}" | awk '{print $1}')"
    if [[ "${remote_before}" != "${local_sha}" ]]; then
      rsync -az --partial "${REMOTE}:${REMOTE_CHECKPOINT}" "${CHECKPOINT}"
      local_sha="$(sha256sum "${CHECKPOINT}" | awk '{print $1}')"
    fi
    remote_after="$(ssh -o BatchMode=yes "${REMOTE}" sha256sum "${REMOTE_CHECKPOINT}" | awk '{print $1}')"
    if [[ "${remote_before}" == "${remote_after}" && "${remote_after}" == "${local_sha}" ]]; then
      break
    fi
    echo "epoch-550 checkpoint changed or mismatched during transfer; retrying" >&2
    sleep 10
  done
fi
printf '%s  %s\n' "${local_sha}" "$(basename "${CHECKPOINT}")" > "${RECEIPT}"

export PYTHONUNBUFFERED=1
export MDLARC_DISABLE_MODEL_COMPILE=1
export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BASELINE="${RUNS}/epoch550_holdout30_airv128"
if [[ ! -f "${BASELINE}/VERIFY_COMPLETE" ]]; then
  wait_for_gpu
  mkdir -p "${BASELINE}"
  "${PYTHON}" "${REPO}/ttt_airv.py" \
    --checkpoint "${CHECKPOINT}" \
    --challenges "${ROOT}/data/holdout30_challenges.json" \
    --solutions "${ROOT}/data/holdout30_solutions.json" \
    --run-dir "${BASELINE}" \
    --ttt-steps 0 \
    --ttt-batch-size 32 \
    --airv-views 128 \
    --eval-batch-size 32 \
    --seed 42 >> "${BASELINE}/driver.log" 2>&1
  "${PYTHON}" scripts/verify_mdlarc_checkpoint_airv128.py \
    --root "${ROOT}" --epoch 550 --ttt-steps 0 --panel full \
    --require-task-rng >> "${BASELINE}/driver.log" 2>&1
fi

MDLARC_EVAL_REPO="${REPO}" MDLARC_REQUIRE_TASK_RNG=1 \
  /bin/bash scripts/run_local_mdlarc_checkpoint_ttt1000_airv128.sh 550 first10

"${PYTHON}" - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903")
out = root / "epoch550_midpoint"
rows = {}
for label, run_name in (
    ("airv128", "epoch550_holdout30_airv128"),
    ("ttt1000_airv128", "epoch550_first10_ttt1000_airv128"),
):
    run = root / "runs" / run_name
    report = json.loads((run / "verification.json").read_text())
    if report.get("status") != "verified_complete" or report.get("task_rng_verified") is not True:
        raise ValueError(f"{run_name}: task-scoped RNG verification missing")
    rows[label] = {
        "run": run_name,
        "verification_sha256": hashlib.sha256((run / "verification.json").read_bytes()).hexdigest(),
        "independent_score": report["evaluation"]["independent_score"],
    }
checkpoint = root / "checkpoints/model.epoch550.pt"
payload = {
    "status": "verified_complete",
    "epoch": 550,
    **rows,
    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
}
temporary = out / "verification.json.tmp"
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(out / "verification.json")
(out / "VERIFY_COMPLETE").touch()
PY

echo "epoch-550 midpoint verified at $(date --iso-8601=seconds)"
