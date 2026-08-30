#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
bundle=/home/ubuntu/arc2026-staged/w512-expanded-bank-ensemble3-v1-20260830
root=/home/ubuntu/arc2026/eval_out/w512_candidate_verifier_expanded_nvfp4_ensemble3_v1_gh200a_20260830
archive=/media/jcole75/8T/arc2026-runs/w512_candidate_verifier_expanded_nvfp4_ensemble3_v1_gh200a_20260830
unit=arc-gh200a-w512-candidate-verifier-expanded-nvfp4-ensemble3-v1-20260830.service
container=qwen38-opencode-precommit-fixed-c30
bank=$repo/docs/experiments/w512_candidate_verifier_expanded_nvfp4_full30_bank_v1_20260830.json
panel=$repo/docs/experiments/w512_candidate_verifier_full30_panel_20260830.json
challenges=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
plan=$repo/docs/experiments/w512_candidate_verifier_expanded_nvfp4_ensemble3_plan_20260830.json
stage=$(mktemp -d /tmp/w512-expanded-bank-ensemble3.XXXXXX)
collection=

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cleanup() {
  [[ ! -d "$stage" ]] || rm -rf -- "$stage"
  [[ -z "${collection:-}" || ! -d "$collection" ]] || rm -rf -- "$collection"
}
trap cleanup EXIT

printf '%s  %s\n' 93f943f5efc41a596ba5d0efe95519792e092c0248c8e7111771a4a5b9a45ea4 "$bank" | sha256sum -c --quiet
printf '%s  %s\n' f67a6c9928cb136cfd739c21215de40fac8533b2d0a79fdca88c1fdb2583e704 "$panel" | sha256sum -c --quiet
printf '%s  %s\n' 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c "$challenges" | sha256sum -c --quiet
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

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  test ! -e '$bundle' -a ! -e '$root'
  test \"\$(sudo docker inspect -f '{{.State.Running}}' '$container')\" = true
  curl -fsS --max-time 5 http://127.0.0.1:8000/health >/dev/null
  test \"\$(curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])')\" = qwen38-nvfp4
  ! pgrep -af '[r]un_nvarc_opencode_fallback.py|[o]rchestrate_opencode_experiment_queue.py|[t]rain_qwen35_arc_opsd_lora.py|[e]valuate_candidate_input_verifier.py|[p]retrain.py' | grep -q .
  mkdir -p '$bundle'
"
rsync -a --checksum "$stage/" "$host:$bundle/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "
  set -Eeuo pipefail
  cd '$bundle' && sha256sum -c --quiet SHA256SUMS
  sudo systemd-run --unit='$unit' --collect --uid=ubuntu --gid=ubuntu \
    --property=TimeoutStopSec=180 --property=RuntimeMaxSec=7200 \
    /bin/bash '$bundle/drm/scripts/run_gh200a_w512_expanded_bank_ensemble3_eval_20260830.sh'
"
say "launched expanded-bank W512 ensemble3 evaluation as $unit"

while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$root/RESULT_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -f '$root/FAILED'"; then
    printf 'remote expanded-bank evaluation failed; artifacts preserved at %s\n' "$root" >&2
    exit 20
  fi
  sleep 20
done

collection=$(mktemp -d "${archive}.staging.XXXXXX")
rsync -a --checksum "$host:$root/" "$collection/"
(cd "$collection" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$collection"
mv "$collection" "$archive"
collection=
say "immutable expanded-bank verifier metrics collected at $archive"
