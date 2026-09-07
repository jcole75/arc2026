#!/usr/bin/env bash
set -Eeuo pipefail

# Build the exact remote input bundle locally. This script never contacts or
# mutates a GPU host. The ownership.env release receipt is deliberately absent.
repo=/home/jcole75/arc2026
output=${AWBC_BUNDLE_OUTPUT:-$repo/eval_out/qwen38_opencode_full_context_awbc_v3_remote_bundle_20260902}
tokenizer_source=/media/jcole75/8T/arc2026-runs/reference-qwen38-nvfp4-served-tokenizer-20260902
temporary=$(mktemp -d "$repo/eval_out/.qwen38-full-context-awbc-v3-bundle.XXXXXX")
published=false

cleanup() {
  if [[ "$published" != true && -d "$temporary" ]]; then
    rm -rf -- "$temporary"
  fi
}
trap cleanup EXIT INT TERM HUP

[[ "$(id -un)" == jcole75 ]]
[[ ! -e "$output" ]]
[[ -d "$tokenizer_source" ]]

verify_sha() {
  local path=$1 expected=$2
  [[ "$(sha256sum "$path" | awk '{print $1}')" == "$expected" ]]
}

verify_sha "$repo/docs/experiments/qwen38_opencode_full_context_awbc_v3_sweep_plan_20260902.json" 7e691e5d77cec9f962adb1bf73f11ddacd77565b09b5feae983301c05099cac9
verify_sha "$repo/scripts/train_qwen38_opencode_full_context_awbc_checkpoint_arm.py" f188463ce70d1f5c37a7beeb44c54ea3bffb6310e021074b4f4a1edf286f9bea
verify_sha "$repo/scripts/run_qwen38_opencode_full_context_awbc_validation.py" fd5c6f06af563181c6135f298ede05534681ab0b49dd2a5e841bf597fd78334d
verify_sha "$repo/scripts/score_qwen38_opencode_full_context_awbc_validation.py" 6f424f6e7abca606ebc17d45dfb4a34f07486976782e351e2ef69d5ccd432499
verify_sha "$repo/scripts/select_qwen38_opencode_full_context_awbc_v3_checkpoint.py" 813865ba6e9c78e799777c366d5ccd31579345f7a52a5cbeed2a0fdba54873f3
verify_sha "$repo/scripts/build_opencode_state_action_journal.py" 577f138ba7273ed93b1ee2a3e754b6f44f6ffea91f45de440ab524846236a099
verify_sha "$repo/scripts/eval_opencode_precommit_reconcile_arc2.py" dc686a6d833072c4969c8767d0984ae74255fc2bb9c7297ef3b3652394f4d598
verify_sha "$repo/scripts/arc_eval_parse.py" 95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0
verify_sha "$repo/scripts/launch_gh200b_qwen38_full_context_awbc_v3_20260902.sh" bfcd67c5dcd5169ae3e508f6cfccb88eb907ffb5a83da470ad7257dd0d6ddd14
verify_sha "$repo/scripts/arc-gh200b-qwen38-full-context-awbc-v3-20260902.service" bf287ff727b98c2699bb1ebe9534d2ace03494cf081820836c2a362bbb66140b
verify_sha "$repo/src/modules/opencode_arc_runner.py" ea75d0c367a48bd4d9978536ccdc9ffb3028960ea7eca56d3b020b4efef27810
verify_sha "$repo/src/modules/arc_tools.py" 59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
verify_sha "$repo/data/arc-agi-2_evaluation_challenges.json" e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8
verify_sha "$repo/eval_out/qwen38_opencode_full_context_action_bc_train18_v1_20260902/SHA256SUMS" d2359f7ea490d2fcff6784cf4803016d9fbeb79b2dd6aaf73842ada6da796d9b
verify_sha "$repo/eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902/SHA256SUMS" bcf4ba7cf440f5efbf0bd597cd63a9c0f2713dcb463446733f3a6e87a2760ca8
verify_sha "$tokenizer_source/tokenizer.json" 06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523
verify_sha "$tokenizer_source/tokenizer_config.json" 529f30018c36dca5387c99b5edf368287f386f2c32d3790aa7141956bc5119fa
verify_sha "$tokenizer_source/chat_template.jinja" 12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce
verify_sha "$tokenizer_source/vocab.json" ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003
(cd "$repo/eval_out/qwen38_opencode_full_context_action_bc_train18_v1_20260902" && sha256sum -c --quiet SHA256SUMS)
(cd "$repo/eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902" && sha256sum -c --quiet SHA256SUMS)

copy_file() {
  local relative=$1 mode=${2:-0644}
  install -D -m "$mode" "$repo/$relative" "$temporary/$relative"
}

copy_file docs/experiments/qwen38_opencode_full_context_awbc_v3_sweep_plan_20260902.json
copy_file data/arc-agi-2_evaluation_challenges.json
copy_file scripts/train_qwen38_opencode_full_context_awbc_checkpoint_arm.py 0755
copy_file scripts/run_qwen38_opencode_full_context_awbc_validation.py 0755
copy_file scripts/score_qwen38_opencode_full_context_awbc_validation.py 0755
copy_file scripts/select_qwen38_opencode_full_context_awbc_v3_checkpoint.py 0755
copy_file scripts/build_opencode_state_action_journal.py 0755
copy_file scripts/eval_opencode_precommit_reconcile_arc2.py 0755
copy_file scripts/arc_eval_parse.py 0755
copy_file scripts/launch_gh200b_qwen38_full_context_awbc_v3_20260902.sh 0755
copy_file scripts/arc-gh200b-qwen38-full-context-awbc-v3-20260902.service
copy_file src/__init__.py
copy_file src/modules/__init__.py
copy_file src/modules/arc_tools.py 0755
copy_file src/modules/opencode_arc_runner.py

mkdir -p "$temporary/eval_out" "$temporary/reference-tokenizer"
cp -a \
  "$repo/eval_out/qwen38_opencode_full_context_action_bc_train18_v1_20260902" \
  "$temporary/eval_out/"
cp -a \
  "$repo/eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902" \
  "$temporary/eval_out/"
for name in tokenizer.json tokenizer_config.json chat_template.jinja vocab.json; do
  install -m 0644 "$tokenizer_source/$name" "$temporary/reference-tokenizer/$name"
done

[[ -z "$(find "$temporary" -type f -iname '*solutions*' -print -quit)" ]]
find "$temporary" -type f ! -name STAGE_SHA256SUMS ! -name BUNDLE_COMPLETE -printf '%P\0' |
  sort -z | while IFS= read -r -d '' relative; do
    sha256sum "$temporary/$relative" | sed "s#  $temporary/#  #"
  done >"$temporary/STAGE_SHA256SUMS"
(cd "$temporary" && sha256sum -c --quiet STAGE_SHA256SUMS)
stage_sha=$(sha256sum "$temporary/STAGE_SHA256SUMS" | awk '{print $1}')
printf 'utc=%s\nstatus=complete\nstage_sha256s_sha256=%s\nownership_release_included=false\n' \
  "$(date -u +%FT%TZ)" "$stage_sha" >"$temporary/BUNDLE_COMPLETE"
mv "$temporary" "$output"
published=true
trap - EXIT INT TERM HUP
printf 'bundle=%s\nstage_sha256s_sha256=%s\n' "$output" "$stage_sha"
