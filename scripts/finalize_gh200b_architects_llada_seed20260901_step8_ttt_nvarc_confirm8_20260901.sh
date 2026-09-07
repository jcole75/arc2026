#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
run_id=architects_llada_seed20260901_step8_ttt_nvarc_confirm8_gh200b_20260901
remote_root=${LLADA_REMOTE_ROOT:-/home/ubuntu/arc2026/eval_out/$run_id}
remote_bundle=${LLADA_REMOTE_BUNDLE:-/home/ubuntu/arc2026-staged/architects-llada-seed20260901-step8-ttt-nvarc-confirm8-20260901}
archive=${LLADA_ARCHIVE:-/media/jcole75/8T/arc2026-runs/$run_id}
decision=${LLADA_DECISION:-/media/jcole75/8T/arc2026-runs/nvarc93k_llada_seed20260901_step8_ttt_confirm8_decision_20260901}
nvarc=/media/jcole75/8T/arc2026-runs/nvarc93k_exact_kaggle_runtime_confirm8_local3090_20260901
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
tasks=78332cb0,dd6b8c4b,7666fa5d,581f7754,53fb4810,446ef5d2,332f06d7,b6f77b65

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
seal() {
  local root=$1 manifest
  manifest=$(mktemp)
  (cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$manifest")
  mv "$manifest" "$root/SHA256SUMS"
  (cd "$root" && sha256sum -c --quiet SHA256SUMS)
  chmod -R a-w "$root"
}

cd "$repo"
if [[ -e "$decision/AUDIT_COMPLETE" ]]; then
  (cd "$decision" && sha256sum -c --quiet SHA256SUMS)
  exit 0
fi
[[ ! -e "$archive" && ! -e "$decision" ]]
say 'waiting for seed-step8 TTT confirm8'
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/COMPLETE'"; then break; fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then exit 13; fi
  sleep 20
done

work=$(mktemp -d /tmp/llada-seed-step8-ttt-finalize.XXXXXX)
stage=
cleanup() {
  if [[ -d "$work" ]]; then chmod -R u+w "$work"; rm -rf -- "$work"; fi
  if [[ -n "${stage:-}" && -d "$stage" ]]; then chmod -R u+w "$stage"; rm -rf -- "$stage"; fi
}
trap cleanup EXIT
mkdir -p "$work/run" "$work/frozen_bundle" "$work/source"
rsync -a --checksum --protect-args "$host:$remote_root/" "$work/run/"
rsync -a --checksum --protect-args "$host:$remote_bundle/" "$work/frozen_bundle/"
(cd "$work/frozen_bundle" && sha256sum -c --quiet SHA256SUMS)
cp --reflink=auto scripts/finalize_gh200b_architects_llada_seed20260901_step8_ttt_nvarc_confirm8_20260901.sh "$work/source/"
cp --reflink=auto scripts/audit_nvarc93k_llada_positive3_gate.py "$work/source/"

for step in 0 5 16 32; do
  python3 scripts/score_architects_llada_holdout.py \
    --submission "$work/run/run/submission_step_${step}.json" --solutions "$solutions" \
    --plan "$work/run/plan.json" --output "$work/run/independent_score_step_${step}.json"
done
touch "$work/AUDIT_COMPLETE"
seal "$work"
stage=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$work/" "$stage/"
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
mv "$stage" "$archive"
stage=

mkdir -p "$decision"
for step in 0 5 16 32; do
  for policy in fixed-second fixed-second-llada2; do
    suffix=llada1
    [[ "$policy" == fixed-second ]] || suffix=llada2
    python3 scripts/audit_nvarc93k_llada_positive3_gate.py \
      --nvarc-run "$nvarc" --llada-archive "$archive" \
      --challenges "$challenges" --solutions "$solutions" --task-ids "$tasks" \
      --llada-run-subdir run/run \
      --llada-step "$step" --merge-policy "$policy" --allow-canonical-default-missing \
      --output-dir "$decision/step_${step}_${suffix}"
  done
done

python3 - "$decision" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
steps = (0, 5, 16, 32)
policies = ("llada1", "llada2")
curve = {}
for step in steps:
  for policy in policies:
    key = f"{step}_{policy}"
    report_path = root / f"step_{key}" / "report.json"
    report = json.loads(report_path.read_text())
    curve[key] = {
        "step": step,
        "llada_attempt": "attempt_1" if policy == "llada1" else "attempt_2",
        "baseline_top2_points": report["baseline"]["official_top2_points"],
        "raw_llada_top2_points": report["raw_llada"]["official_top2_points"],
        "merged_top2_points": report["merged"]["official_top2_points"],
        "delta_official_top2_points": report["delta_official_top2_points"],
        "gained_query_keys": report["gained_query_keys"],
        "lost_query_keys": report["lost_query_keys"],
        "promotion_approved": report["promotion_gate"]["approved"],
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    }
eligible = [key for key, row in curve.items() if row["promotion_approved"]]
winner = max(
    eligible,
    key=lambda key: (
        curve[key]["delta_official_top2_points"],
        curve[key]["merged_top2_points"],
        -curve[key]["step"],
        curve[key]["llada_attempt"] == "attempt_1",
    ),
    default=None,
)
summary = {
    "status": "complete",
    "label_safe": True,
    "panel_is_unbiased": False,
    "configuration_selected_on_same_panel": True,
    "curve": curve,
    "winner": winner,
    "winner_step": None if winner is None else curve[winner]["step"],
    "winner_llada_attempt": None if winner is None else curve[winner]["llada_attempt"],
    "promote_to_kaggle_packaging": winner is not None,
    "promotion_rule": "positive NVARC top2 task-macro delta with zero lost query hits",
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY

touch "$decision/AUDIT_COMPLETE"
seal "$decision"
say "immutable seed-step8 TTT decision complete: $decision"
