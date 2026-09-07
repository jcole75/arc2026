#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
bundle=/home/ubuntu/arc2026-staged/w512-cap24-group-gate-20260830
remote_root=/home/ubuntu/arc2026/eval_out/w512_candidate_verifier_cap24_group_gate_gh200a_20260830
remote_unit=arc-gh200a-w512-candidate-verifier-cap24-group-gate-20260830.service
remote_runner=$bundle/drm/scripts/run_gh200a_w512_cap24_group_gate_eval_20260830.sh
predecessor=/media/jcole75/8T/arc2026-runs/qwen38_prefix_compaction_dev4_paired_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/w512_candidate_verifier_cap24_group_gate_gh200a_20260830
dashboard_root=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard_html=$dashboard_root/grouped-gh200a-w512-cap24-group-gate-20260830.html
dashboard_json=$dashboard_root/grouped-gh200a-w512-cap24-group-gate-20260830.json
bank=$repo/eval_out/w512_candidate_verifier_cap24_group_bank_20260830.json
panel=$repo/docs/experiments/w512_candidate_verifier_full30_panel_20260830.json
split=$repo/docs/experiments/arc2_holdout30_label_free_panels_v1.json
plan=$repo/docs/experiments/w512_candidate_verifier_cap24_group_gate_plan_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

bank_sha=837d0d6d698b10eb2ca9c7463c82ee544a7c5a839dd27fe2cff825152de56685
panel_sha=f67a6c9928cb136cfd739c21215de40fac8533b2d0a79fdca88c1fdb2583e704
split_sha=7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad
plan_sha=88e6637ea699e03a9b6022d4a0926b789d5f9b67a21a4dc2aa4fe5952cc242d6
challenge_sha=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
solution_sha=ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
stage=$(mktemp -d /tmp/w512-cap24-group-gate.XXXXXX)
collection=
cleanup() {
  [[ ! -d "$stage" ]] || rm -rf -- "$stage"
  [[ -z "${collection:-}" || ! -d "$collection" ]] || rm -rf -- "$collection"
}
trap cleanup EXIT

printf '%s  %s\n' "$bank_sha" "$bank" | sha256sum -c --quiet
printf '%s  %s\n' "$panel_sha" "$panel" | sha256sum -c --quiet
printf '%s  %s\n' "$split_sha" "$split" | sha256sum -c --quiet
printf '%s  %s\n' "$plan_sha" "$plan" | sha256sum -c --quiet
printf '%s  %s\n' "$challenge_sha" "$challenges" | sha256sum -c --quiet
printf '%s  %s\n' "$solution_sha" "$solutions" | sha256sum -c --quiet
[[ ! -e "$archive" ]]

mkdir -p "$stage/drm" "$stage/inputs" "$stage/docs/experiments"
rsync -a --delete \
  --exclude='.git/' --exclude='data/' --exclude='checkpoints/' \
  --exclude='results/' --exclude='runs/' --exclude='wandb/' \
  --exclude='__pycache__/' --exclude='*.pyc' \
  "$repo/drm/DenoisingRecursionModels/" "$stage/drm/"
cp "$bank" "$stage/inputs/candidate_bank.json"
cp "$panel" "$stage/inputs/panel.json"
cp "$challenges" "$stage/inputs/challenges.json"
cp "$plan" "$stage/docs/experiments/"
if find "$stage/inputs" -maxdepth 1 -type f -iname '*solution*' -print -quit | grep -q .; then
  printf 'refusing solution artifact in ranking bundle\n' >&2
  exit 10
fi
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test ! -e '$bundle' -a ! -e '$remote_root'; mkdir -p '$bundle'"
rsync -a --checksum "$stage/" "$host:$bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "cd '$bundle' && sha256sum -c --quiet SHA256SUMS; test ! -e inputs/solutions.json"
say 'label-safe capped-24K verifier bundle staged; waiting for the paired prefix-compaction audit'

while [[ ! -f "$predecessor/AUDIT_COMPLETE" ]]; do
  sleep 20
done
(cd "$predecessor" && sha256sum -c --quiet SHA256SUMS)
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "sudo systemctl is-active --quiet arc-gh200a-qwen38-prefix-compaction-dev4-paired-20260830.service"; do
  sleep 5
done

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$remote_root'
  cd '$bundle' && sha256sum -c --quiet SHA256SUMS
  test \"\$(sudo docker inspect -f '{{.State.Running}}' qwen38-opencode-precommit-fixed-c30)\" = true
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[e]valuate_candidate_input_verifier.py|[p]retrain.py' | grep -q .
  sudo systemd-run --unit='$remote_unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=TimeoutStopSec=180 --property=RuntimeMaxSec=3600 \
    /bin/bash '$remote_runner'
"
say "launched capped-24K W512 gate as $remote_unit"

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/RESULT_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$remote_root/FAILED'"; then
    printf 'remote capped-24K verifier failed; artifacts preserved at %s\n' "$remote_root" >&2
    exit 20
  fi
  sleep 20
done

collection=$(mktemp -d "$(dirname "$archive")/.w512-cap24-group-gate.XXXXXX")
rsync -a --checksum "$host:$remote_root/" "$collection/"
(
  cd "$collection"
  sha256sum -c --quiet SHA256SUMS
  mv SHA256SUMS REMOTE_SHA256SUMS
)
mkdir -p "$collection/controller_code"
cp "$repo/scripts/rerank_w512_candidate_metrics.py" \
  "$repo/scripts/score_w512_grouped_source_policy.py" \
  "$repo/scripts/render_w512_grouped_source_dashboard.py" \
  "$collection/controller_code/"
cp "$split" "$collection/paired_split.json"

python3 - "$collection/formula_plan.json" "$collection/seed43/ranking/ranking_details.json" "$plan" <<'PY_FORMULA'
import hashlib,json,sys
from pathlib import Path
out,details_path,gate_path=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
details=json.loads(details_path.read_text())
gate=json.loads(gate_path.read_text())
payload={
 'format_version':1,
 'protocol':'w512-cap24-preregistered-formula-v1',
 'ranking_input':{
  'checkpoint_sha256':gate['ranking_input']['checkpoint_sha256'],
  'candidate_bank_sha256':gate['ranking_input']['candidate_bank_sha256'],
  'ranking_details_sha256':sha(details_path),
  'paired_split_sha256':gate['ranking_input']['paired_split_sha256'],
  'mask_rates':gate['ranking_input']['mask_rates'],
 },
 'formulas':[{
  'name':gate['selection']['fixed_formula'],
  'kind':'accuracy_mean','field':'input_masked_accuracy',
  'rates':gate['ranking_input']['mask_rates'],
 }],
}
assert details['selection_used_solution_labels'] is False
assert details['checkpoint_sha256']==payload['ranking_input']['checkpoint_sha256']
assert details['candidate_bank_sha256']==payload['ranking_input']['candidate_bank_sha256']
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_FORMULA
python3 "$repo/scripts/rerank_w512_candidate_metrics.py" \
  --plan "$collection/formula_plan.json" \
  --details "$collection/seed43/ranking/ranking_details.json" \
  --output "$collection/formula_rankings.json" \
  --receipt "$collection/FORMULA_RANKING_RECEIPT.json"
python3 "$repo/scripts/score_w512_grouped_source_policy.py" \
  --plan "$plan" --rankings "$collection/formula_rankings.json" \
  --receipt "$collection/FORMULA_RANKING_RECEIPT.json" \
  --candidate-bank "$collection/seed43/candidate_bank.json" \
  --split "$split" --solutions "$solutions" \
  --output "$collection/grouped_source_score.json"

python3 - "$collection/promotion.json" "$collection/grouped_source_score.json" "$plan" <<'PY_PROMOTION'
import json,sys
from pathlib import Path
out,score_path,plan_path=map(Path,sys.argv[1:])
score=json.loads(score_path.read_text()); plan=json.loads(plan_path.read_text())
selected=score['selected']; gate=plan['promotion']
def delta(panel,key):
    return selected[panel]['hybrid_top2'][key]-selected[panel]['primary_top1'][key]
checks={
 'confirm15_additive_points':delta('confirm15','official_points') >= gate['minimum_confirm15_additive_points'],
 'full30_additive_points':delta('full30','official_points') >= gate['minimum_full30_additive_points'],
 'full30_additive_exact_tasks':delta('full30','fully_solved_tasks') >= gate['minimum_full30_additive_exact_tasks'],
 'attempt1_preserved':gate['attempt_1_must_be_bit_identical_to_primary'] is True,
}
payload={'status':'complete','promoted':all(checks.values()),'checks':checks,
 'confirm15_delta_points':delta('confirm15','official_points'),
 'full30_delta_points':delta('full30','official_points'),
 'full30_delta_exact_tasks':delta('full30','fully_solved_tasks')}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_PROMOTION
python3 "$repo/scripts/render_w512_grouped_source_dashboard.py" \
  --score "$collection/grouped_source_score.json" --promotion "$collection/promotion.json" \
  --output-json "$collection/dashboard.json" --output-html "$collection/dashboard.html"

cp "$plan" "$collection/gate_plan.json"
touch "$collection/AUDIT_COMPLETE"
(
  cd "$collection"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
find "$collection" -type f -exec chmod 0444 {} +
find "$collection" -type d -exec chmod 0555 {} +
mv "$collection" "$archive"
collection=
mkdir -p "$dashboard_root"
cp "$archive/dashboard.html" "$dashboard_html"
cp "$archive/dashboard.json" "$dashboard_json"
say "immutable capped-24K W512 gate archived at $archive"
