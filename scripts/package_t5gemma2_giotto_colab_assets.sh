#!/usr/bin/env bash
set -euo pipefail

ADAPTER_DIR="${ADAPTER_DIR:-/media/jcole75/8T/arc2026-models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624/chunk_0050}"
HOLDOUT_DIR="${HOLDOUT_DIR:-/media/jcole75/8T/1aaa-2026-arc-data/work/arc_agi2_eval_holdout30}"
OUT="${OUT:-/tmp/t5gemma2_giotto_cv_assets.tgz}"

work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

asset_root="$work_dir/giotto_cv_assets"
mkdir -p "$asset_root/chunk_0050" "$asset_root/arc_agi2_eval_holdout30"

for name in \
  README.md \
  adapter_config.json \
  adapter_model.safetensors \
  pretraining_metrics.json \
  tokenizer.json \
  tokenizer_config.json \
  training_args.bin
do
  cp "$ADAPTER_DIR/$name" "$asset_root/chunk_0050/$name"
done

cp "$HOLDOUT_DIR"/arc-agi-2_evaluation_holdout30_challenges.json "$asset_root/arc_agi2_eval_holdout30/"
cp "$HOLDOUT_DIR"/arc-agi-2_evaluation_holdout30_solutions.json "$asset_root/arc_agi2_eval_holdout30/"
cp "$HOLDOUT_DIR"/manifest.json "$asset_root/arc_agi2_eval_holdout30/" 2>/dev/null || true
cp "$HOLDOUT_DIR"/holdout_ids.txt "$asset_root/arc_agi2_eval_holdout30/" 2>/dev/null || true

mkdir -p "$(dirname "$OUT")"
tar -C "$work_dir" -czf "$OUT" giotto_cv_assets
du -h "$OUT"
