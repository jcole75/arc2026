#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
train_root=${VERIFIER_TRAIN_ROOT:-/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier5k_v2_gh200a_20260830}
train_unit=${VERIFIER_TRAIN_UNIT:-arc-gh200a-w512-conjoint-verifier5k-v2-20260830.service}
bundle_remote=${VERIFIER_EVAL_BUNDLE_REMOTE:-/home/ubuntu/arc2026-staged/w512-conjoint-verifier-eval8-v3-20260830}
eval_root=${VERIFIER_EVAL_ROOT:-/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier_independent8_eval_v2_gh200a_20260830}
eval_unit=${VERIFIER_EVAL_UNIT:-arc-gh200a-w512-conjoint-verifier-independent8-eval-v2-20260830.service}
runner=$bundle_remote/drm/scripts/run_gh200a_w512_candidate_verifier_independent8_eval_20260830.sh
bank=${VERIFIER_BANK:-$repo/docs/experiments/w512_candidate_verifier_independent8_candidate_bank_20260830.json}
panel=${VERIFIER_PANEL:-$repo/docs/experiments/qwen38_opsd_step5_independent8_panel_20260830.json}
panel_key=${VERIFIER_PANEL_KEY:-dev_task_ids}
checkpoint_step=${VERIFIER_CHECKPOINT_STEP:-5000}
checkpoint_sha=${VERIFIER_CHECKPOINT_SHA:-606dedd4bb8c7b19e1679045c657ecab61e2cc4749cb24a07bfdca9e0c3158e1}
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
bank_sha=${VERIFIER_BANK_SHA:-c2c650b763382f00237757aa22e1d2a6d09d5642ca1996c7625f3e02cbb4bc9c}
panel_sha=${VERIFIER_PANEL_SHA:-440ebe4a7a234afad3cc362aec3ab6e07db4df3ee2d84f690ad9352df6a9ae4b}
challenge_sha=5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
archive=${VERIFIER_ARCHIVE:-/media/jcole75/8T/arc2026-runs/w512_conjoint_verifier_independent8_eval_v2_gh200a_20260830}
dashboard_root=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard
dashboard_html=${VERIFIER_DASHBOARD_HTML:-$dashboard_root/grouped-gh200a-w512-conjoint-verifier-independent8-v2-20260830.html}
dashboard_json=${VERIFIER_DASHBOARD_JSON:-$dashboard_root/grouped-gh200a-w512-conjoint-verifier-independent8-v2-20260830.json}

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
stage=$(mktemp -d /tmp/w512-conjoint-verifier-eval8-v2-bundle.XXXXXX)
cleanup() { rm -rf -- "$stage"; }
trap cleanup EXIT

echo "$bank_sha  $bank" | sha256sum -c --quiet
echo "$panel_sha  $panel" | sha256sum -c --quiet
echo "$challenge_sha  $challenges" | sha256sum -c --quiet
[[ "$checkpoint_step" =~ ^[1-9][0-9]*$ ]]
[[ "$checkpoint_sha" == from_training_audit || "$checkpoint_sha" =~ ^[0-9a-f]{64}$ ]]
[[ -s "$solutions" && ! -e "$archive" ]]

mkdir -p "$stage/drm" "$stage/inputs"
rsync -a --delete \
  --exclude='.git/' --exclude='data/' --exclude='checkpoints/' \
  --exclude='results/' --exclude='runs/' --exclude='wandb/' \
  --exclude='__pycache__/' --exclude='*.pyc' \
  "$repo/drm/DenoisingRecursionModels/" "$stage/drm/"
cp "$bank" "$stage/inputs/candidate_bank.json"
cp "$panel" "$stage/inputs/panel.json"
cp "$challenges" "$stage/inputs/challenges.json"
if find "$stage/inputs" -maxdepth 1 -type f -iname '*solution*' -print -quit | grep -q .; then
  echo 'refusing solution artifact in ranking bundle' >&2
  exit 10
fi
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test ! -e '$bundle_remote' && test ! -e '$eval_root' && mkdir -p '$bundle_remote'"
rsync -a --checksum "$stage/" "$host:$bundle_remote/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "cd '$bundle_remote' && sha256sum -c --quiet SHA256SUMS && test ! -e inputs/solutions.json"
say 'label-safe conjoint evaluation v2 bundle staged on A; waiting for verifier training audit'

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$train_root/TRAINING_AUDIT_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$train_root/FAILED'"; then
    say 'training failed; evaluation remains unlaunched'
    exit 20
  fi
  sleep 30
done
if [[ "$checkpoint_sha" == from_training_audit ]]; then
  checkpoint_sha=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "python3 -c 'import json; print(json.load(open(\"$train_root/checkpoint_audit.json\"))[\"final_checkpoint_sha256\"])'")
fi
[[ "$checkpoint_sha" =~ ^[0-9a-f]{64}$ ]]
while ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "sudo systemctl is-active --quiet '$train_unit'"; do
  sleep 5
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  cd '$train_root' && sha256sum -c --quiet SHA256SUMS
  test -f TRAINING_COMPLETE -a -f TRAINING_AUDIT_COMPLETE
  test ! -e '$eval_root'
  cd '$bundle_remote' && sha256sum -c --quiet SHA256SUMS
  if sudo systemctl is-active --quiet '$train_unit'; then exit 22; fi
  ! pgrep -af '[p]retrain.py|[e]valuate_candidate_input_verifier.py' | grep -q .
  ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'
  sudo systemd-run --unit='$eval_unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=TimeoutStopSec=120 --working-directory='$bundle_remote/drm' \
    /usr/bin/env \
      VERIFIER_EVAL_BUNDLE='$bundle_remote' \
      VERIFIER_EVAL_ROOT='$eval_root' \
      VERIFIER_TRAIN_ROOT='$train_root' \
      VERIFIER_BANK_SHA='$bank_sha' \
      VERIFIER_PANEL_SHA='$panel_sha' \
      VERIFIER_PANEL_KEY='$panel_key' \
      VERIFIER_CHECKPOINT_STEP='$checkpoint_step' \
      VERIFIER_CHECKPOINT_SHA='$checkpoint_sha' \
      /bin/bash '$runner'
"

for _ in $(seq 1 180); do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$eval_root/EVALUATION_STARTED'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$eval_root/FAILED'"; then
    exit 23
  fi
  sleep 5
done
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -f '$eval_root/EVALUATION_STARTED'; test ! -e '$eval_root/FAILED'"
say "label-safe ranking launched as $eval_unit"

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$eval_root/EVALUATION_AUDIT_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$eval_root/FAILED'"; then
    say 'candidate ranking failed; preserving remote artifacts'
    exit 24
  fi
  sleep 30
done
say 'ranking receipt is frozen; beginning controller-only solution scoring'

mkdir -p "$(dirname "$archive")" "$dashboard_root"
collection=$(mktemp -d "$(dirname "$archive")/.w512-conjoint-verifier-eval8-v2.XXXXXX")
rsync -a --checksum "$host:$eval_root/" "$collection/"
(
  cd "$collection"
  sha256sum -c --quiet SHA256SUMS
  mv SHA256SUMS REMOTE_SHA256SUMS
)
mkdir -p "$collection/controller_code"
cp "$repo/scripts/score_candidate_verifier_ranking.py" "$collection/controller_code/"
cp "$repo/scripts/render_candidate_verifier_dashboard.py" "$collection/controller_code/"

python3 "$repo/scripts/score_candidate_verifier_ranking.py" \
  --receipt "$collection/ranking/RANKING_RECEIPT.json" \
  --submission "$collection/ranking/ranked_submission.json" \
  --details "$collection/ranking/ranking_details.json" \
  --candidate-bank "$collection/candidate_bank.json" \
  --panel "$collection/panel.json" \
  --solutions "$solutions" \
  --output "$collection/independent_score.json"
python3 "$repo/scripts/render_candidate_verifier_dashboard.py" \
  --score "$collection/independent_score.json" \
  --receipt "$collection/ranking/RANKING_RECEIPT.json" \
  --details "$collection/ranking/ranking_details.json" \
  --training-audit "$collection/training_checkpoint_audit.json" \
  --output-json "$collection/dashboard.json" \
  --output-html "$collection/dashboard.html"

python3 - "$collection/COLLECTION_COMPLETE.json" "$collection" "$solutions" <<'PY_RECEIPT'
import hashlib,json,sys,time
from pathlib import Path
out,root,solutions=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
payload={
 'format_version':1,
 'status':'independently_scored_and_collected',
 'collected_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
 'ranking_frozen_before_solution_access':True,
 'solution_sha256':sha(solutions),
 'artifact_sha256':{
  name:sha(root/name) for name in (
   'ranking/RANKING_RECEIPT.json','ranking/ranked_submission.json',
   'ranking/ranking_details.json','independent_score.json','dashboard.json','dashboard.html'
  )
 },
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_RECEIPT
(
  cd "$collection"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
find "$collection" -type f -exec chmod 0444 {} +
find "$collection" -type d -exec chmod 0555 {} +
mv "$collection" "$archive"
cp "$archive/dashboard.html" "$dashboard_html"
cp "$archive/dashboard.json" "$dashboard_json"
say "immutable verifier archive collected at $archive; dashboard refreshed"
trap - EXIT
cleanup
