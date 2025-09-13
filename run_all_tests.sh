#!/usr/bin/env bash
set -euo pipefail

# Simple runner that executes all augmentation visualization/decoder tests
# and writes a super-index linking their individual report indexes.

usage() {
  cat <<'USAGE'
Usage: ./run_all_tests.sh [options]

Options:
  --base-dir DIR            Base output dir (default: test_reports)
  --tag NAME                Name for this run (default: auto timestamp)
  --aug-tasks N             Augmentation visualization: number of tasks (default: 1)
  --aug-augs N              Augmentation visualization: augs per type (default: 1)
  --combine-vis-tasks N     Combine visualization: number of tasks (default: 2)
  --combine-vote-tasks N    Combine decoder/voting: tasks (default: 1)
  --mixup-vote-tasks N      Mixup-combine decoder/voting: tasks (default: 2)

Examples:
  ./run_all_tests.sh
  ./run_all_tests.sh --tag nightly --aug-tasks 2 --combine-vis-tasks 3
USAGE
}

BASE_DIR="test_reports"
TAG="run_$(date +%Y%m%d_%H%M%S)"
AUG_TASKS=1
AUG_AUGS=1
COMB_VIS_TASKS=2
COMB_VOTE_TASKS=1
MIXUP_VOTE_TASKS=2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-dir) BASE_DIR="$2"; shift 2;;
    --tag) TAG="$2"; shift 2;;
    --aug-tasks) AUG_TASKS="$2"; shift 2;;
    --aug-augs) AUG_AUGS="$2"; shift 2;;
    --combine-vis-tasks) COMB_VIS_TASKS="$2"; shift 2;;
    --combine-vote-tasks) COMB_VOTE_TASKS="$2"; shift 2;;
    --mixup-vote-tasks) MIXUP_VOTE_TASKS="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1"; usage; exit 1;;
  esac
done

ROOT_OUT="$BASE_DIR/$TAG"
mkdir -p "$ROOT_OUT"

echo "Writing reports under: $ROOT_OUT"

# 1) General augmentation visualization
OUT1="$ROOT_OUT/aug_vis"
mkdir -p "$OUT1"
python -m src.tests.test_augmentation_visualization --num-tasks "$AUG_TASKS" --num-augs "$AUG_AUGS" --output-dir "$OUT1" || true

# 2) Combine visualization
OUT2="$ROOT_OUT/combine_vis"
mkdir -p "$OUT2"
python -m src.tests.test_combine_augmentation_visualization --num-tasks "$COMB_VIS_TASKS" --output-dir "$OUT2" || true

# 3) Combine decoder & voting
OUT3="$ROOT_OUT/combine_vote"
mkdir -p "$OUT3"
python -m src.tests.test_combine_decoder_voting --num-tasks "$COMB_VOTE_TASKS" --output-dir "$OUT3" || true

# 4) Mixup-Combine decoder & voting
OUT4="$ROOT_OUT/mixup_vote"
mkdir -p "$OUT4"
python -m src.tests.test_mixup_combine_decoder_voting --num-tasks "$MIXUP_VOTE_TASKS" --output-dir "$OUT4" || true

# Super index
cat > "$ROOT_OUT/index.html" <<HTML
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>ARC Augmentation Test Reports - $TAG</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 20px; }
    h1 { margin-bottom: 8px; }
    .meta { color: #666; margin-bottom: 16px; }
    ul { line-height: 1.7; }
  </style>
<head>
<body>
  <h1>ARC Augmentation Test Reports</h1>
  <div class="meta">Run: $TAG • Base: $ROOT_OUT</div>
  <ul>
    <li><a href="aug_vis/index.html">Augmentation Visualization</a></li>
    <li><a href="combine_vis/index.html">Combine Visualization</a></li>
    <li><a href="combine_vote/index.html">Combine Decoder & Voting</a></li>
    <li><a href="mixup_vote/index.html">Mixup-Combine Decoder & Voting</a></li>
  </ul>
</body>
</html>
HTML

echo "Super index: $ROOT_OUT/index.html"
