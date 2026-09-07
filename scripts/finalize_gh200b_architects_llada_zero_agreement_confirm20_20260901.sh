#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
plan=${LLADA_EARLYSTOP_PLAN:?set LLADA_EARLYSTOP_PLAN}
remote_bundle=${LLADA_EARLYSTOP_REMOTE_BUNDLE:?set LLADA_EARLYSTOP_REMOTE_BUNDLE}
reference=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard81_100_confirm20_ttt16_r4_a8_b2_step16_gh200b_20260901
solutions=$repo/data/arc-agi-1-5_eval_set_100_hard_solutions.json
auditor=$repo/scripts/audit_architects_llada_zero_agreement_confirm20.py
container=qwen38-nvfp4-opencode-taskgroup-c30

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
restore_vllm() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "sudo -n docker start '$container' >/dev/null 2>&1 || true"
}

cd "$repo"
[[ -s "$plan" && -x "$auditor" ]]
(cd "$reference" && sha256sum -c --quiet SHA256SUMS)
run_id=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["run_id"])' "$plan")
remote_root=/home/ubuntu/arc2026/eval_out/$run_id
archive=/media/jcole75/8T/arc2026-runs/$run_id
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" ]]

say "waiting for agreement early-stop hard20: $run_id"
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    restore_vllm
    exit 13
  fi
  sleep 20
done

work=$(mktemp -d /tmp/architects-llada-earlystop20-finalize.XXXXXX)
stage=
cleanup() {
  [[ ! -d "$work" ]] || rm -rf -- "$work"
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle" "$work/source"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
install -m 0444 "$auditor" "$repo/scripts/score_architects_llada_holdout.py" \
  "$repo/scripts/prepare_architects_llada_zero_agreement_confirm20_20260901.py" \
  "$0" "$work/source/"

python3 "$repo/scripts/score_architects_llada_holdout.py" \
  --submission "$work/run/run/submission_step_16.json" \
  --solutions "$solutions" \
  --plan "$work/run/plan.json" \
  --output "$work/run/independent_score.json"
python3 "$auditor" \
  --candidate-root "$work/run" \
  --reference-archive "$reference" \
  --plan "$plan" \
  --score "$work/run/independent_score.json" \
  --output "$work/run/INDEPENDENT_AUDIT.json"

python3 - "$work/run/INDEPENDENT_AUDIT.json" "$work/run/summary.json" <<'PY'
import json
import sys
from pathlib import Path

audit = json.loads(Path(sys.argv[1]).read_text())
summary = {
    "status": "complete",
    "protocol_clean": audit["status"] == "pass" and audit["label_safe"],
    "promotion_pass": audit["promotion_pass"],
    "promotion_failures": audit["promotion_failures"],
    "exact_prediction_identity": audit["step16_predictions_match_reference"],
    "official_score_and_exact_task_set_preserved": audit[
        "official_score_and_exact_task_set_preserved"
    ],
    "exact_top2_task_ids_gained": audit["exact_top2_task_ids_gained"],
    "exact_top2_task_ids_lost": audit["exact_top2_task_ids_lost"],
    "official_top1_points": audit["official_top1_points"],
    "official_top2_points": audit["official_top2_points"],
    "fully_solved_tasks_top2": audit["fully_solved_tasks_top2"],
    "query_hits_top2": audit["query_hits_top2"],
    "agreement_tasks": audit["agreement_tasks"],
    "agreement_fraction": audit["agreement_fraction"],
    "all_disagreements_executed_ttt16": audit["all_disagreements_executed_ttt16"],
    "candidate_wall_seconds": audit["candidate_wall_seconds"],
    "reference_wall_seconds": audit["reference_wall_seconds"],
    "wall_seconds_saved": audit["wall_seconds_saved"],
    "wall_fraction_saved": audit["wall_fraction_saved"],
    "speedup": audit["speedup"],
}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY

touch "$work/AUDIT_COMPLETE"
manifest=$(mktemp)
(cd "$work" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
mv "$manifest" "$work/SHA256SUMS"
(cd "$work" && sha256sum -c --quiet SHA256SUMS)
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
restore_vllm
jq . "$archive/run/summary.json"
say "immutable agreement early-stop hard20 archive complete: $archive"
