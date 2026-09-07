#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

ROOT=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
REPO="${ROOT}/repo_task_rng"
RUNS="${ROOT}/runs"
PYTHON=/home/jcole75/arc2026/.venv/bin/python3
EPOCHS=(500 600 650)
FULL400="${RUNS}/epoch400_holdout30_ttt1000_airv128/VERIFY_COMPLETE"
RNG_PROBE="${ROOT}/task_rng_replay_probe_epoch400/VERIFY_COMPLETE"

mkdir -p "${ROOT}/high_fidelity_progression"
exec >> "${ROOT}/high_fidelity_progression/driver.log" 2>&1

if [[ ! -s "${REPO}/ttt_airv.py" ]] || ! rg -q '^TASK_RNG_SCOPE = ' "${REPO}/ttt_airv.py"; then
  echo "task-scoped-RNG evaluator is missing or unpatched: ${REPO}/ttt_airv.py" >&2
  exit 2
fi

wait_for_file() {
  local wanted=$1
  local failed=${2:-}
  local producer=${3:-}
  while [[ ! -f "${wanted}" ]]; do
    if [[ -n "${failed}" && -f "${failed}" ]]; then
      echo "producer failure marker found while waiting for ${wanted}: ${failed}" >&2
      exit 2
    fi
    if [[ -n "${producer}" ]] && systemctl --user is-failed --quiet "${producer}"; then
      echo "producer service failed while waiting for ${wanted}: ${producer}" >&2
      exit 2
    fi
    sleep 30
  done
}

wait_for_gpu() {
  while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d')" ]]; do
    sleep 30
  done
}

# Preserve the already-running full-panel diagnostic and its deterministic
# replay before adding more checkpoint work.
wait_for_file "${FULL400}" "${RUNS}/epoch400_holdout30_ttt1000_airv128/FAILED" \
  arc-mdlarc-epoch400-full30-ttt1000-airv128-20260903.service
wait_for_file "${RNG_PROBE}" "${ROOT}/task_rng_replay_probe_epoch400/FAILED" \
  arc-mdlarc-task-rng-replay-probe-20260903.service

export PYTHONUNBUFFERED=1
export MDLARC_DISABLE_MODEL_COMPILE=1
export MDLARC_DISABLE_OPTIMIZER_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for epoch in "${EPOCHS[@]}"; do
  checkpoint="$(printf '%s/checkpoints/model.epoch%03d.pt' "${ROOT}" "${epoch}")"
  # The lightweight progression owns download/hash verification and runs first.
  wait_for_file "${checkpoint}.sha256" "" arc-mdlarc-checkpoint-progression-20260903.service
  wait_for_file "${RUNS}/epoch${epoch}_holdout30_airv32/COMPLETE" \
    "${RUNS}/epoch${epoch}_holdout30_airv32/FAILED" arc-mdlarc-checkpoint-progression-20260903.service
  wait_for_file "${RUNS}/epoch${epoch}_first10_ttt100_airv32/COMPLETE" \
    "${RUNS}/epoch${epoch}_first10_ttt100_airv32/FAILED" arc-mdlarc-checkpoint-progression-20260903.service

  baseline="${RUNS}/epoch${epoch}_holdout30_airv128"
  if [[ ! -f "${baseline}/VERIFY_COMPLETE" ]]; then
    wait_for_gpu
    mkdir -p "${baseline}"
    "${PYTHON}" "${REPO}/ttt_airv.py" \
      --checkpoint "${checkpoint}" \
      --challenges "${ROOT}/data/holdout30_challenges.json" \
      --solutions "${ROOT}/data/holdout30_solutions.json" \
      --run-dir "${baseline}" \
      --ttt-steps 0 \
      --ttt-batch-size 32 \
      --airv-views 128 \
      --eval-batch-size 32 \
      --seed 42 >> "${baseline}/driver.log" 2>&1
    "${PYTHON}" scripts/verify_mdlarc_checkpoint_airv128.py \
      --root "${ROOT}" --epoch "${epoch}" --ttt-steps 0 --panel full \
      --require-task-rng >> "${baseline}/driver.log" 2>&1
  fi

  MDLARC_EVAL_REPO="${REPO}" MDLARC_REQUIRE_TASK_RNG=1 \
    /bin/bash scripts/run_local_mdlarc_checkpoint_ttt1000_airv128.sh \
      "${epoch}" first10
done

"${PYTHON}" - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903")
repo = root / "repo_task_rng"
workspace = Path("/home/jcole75/arc2026")
rows = []
for epoch in (500, 600, 650):
    row = {"epoch": epoch}
    for label, run_name in (
        ("airv128", f"epoch{epoch}_holdout30_airv128"),
        ("ttt1000_airv128", f"epoch{epoch}_first10_ttt1000_airv128"),
    ):
        run = root / "runs" / run_name
        if not (run / "VERIFY_COMPLETE").is_file():
            raise FileNotFoundError(run / "VERIFY_COMPLETE")
        report = json.loads((run / "verification.json").read_text())
        if report.get("status") != "verified_complete" or report.get("task_rng_verified") is not True:
            raise ValueError(f"{run_name}: task-scoped RNG verification is missing")
        row[label] = {
            "run": run_name,
            "verification_sha256": hashlib.sha256((run / "verification.json").read_bytes()).hexdigest(),
            "independent_score": report["evaluation"]["independent_score"],
        }
    rows.append(row)
out = root / "high_fidelity_progression"
payload = {
    "status": "verified_complete",
    "epochs": rows,
    "receipts": {
        "evaluator": {
            "path": str(repo / "ttt_airv.py"),
            "sha256": hashlib.sha256((repo / "ttt_airv.py").read_bytes()).hexdigest(),
        },
        "verifier": {
            "path": str(workspace / "scripts/verify_mdlarc_checkpoint_airv128.py"),
            "sha256": hashlib.sha256((workspace / "scripts/verify_mdlarc_checkpoint_airv128.py").read_bytes()).hexdigest(),
        },
        "runner": {
            "path": str(workspace / "scripts/run_local_mdlarc_high_fidelity_progression.sh"),
            "sha256": hashlib.sha256((workspace / "scripts/run_local_mdlarc_high_fidelity_progression.sh").read_bytes()).hexdigest(),
        },
        "challenges": {
            "path": str(root / "data/holdout30_challenges.json"),
            "sha256": hashlib.sha256((root / "data/holdout30_challenges.json").read_bytes()).hexdigest(),
        },
        "solutions": {
            "path": str(root / "data/holdout30_solutions.json"),
            "sha256": hashlib.sha256((root / "data/holdout30_solutions.json").read_bytes()).hexdigest(),
        },
    },
}
(out / "verification.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
(out / "VERIFY_COMPLETE").touch()
PY

echo "high-fidelity mdlARC checkpoint progression complete at $(date --iso-8601=seconds)"
