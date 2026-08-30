#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
arm_a=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_seed20260829_dev8_5_15_50_gh200a_20260829
arm_b=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_seed20260830_dev8_5_15_50_gh200b_20260829
output=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_curve_pair_dev8_5_15_50_20260829
plan=$repo/docs/experiments/qwen38_opsd_learning_curve_dev8_plan_20260829.json
comparator=$repo/scripts/compare_qwen38_opsd_learning_curve.py

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
if [[ -e "$output/AUDIT_COMPLETE" ]]; then
  (cd "$output" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing OPSD pair comparison: $output"
  exit 0
fi
if [[ -e "$output" ]]; then
  say "refusing to overwrite incomplete pair comparison: $output" >&2
  exit 12
fi

say 'waiting for both independently audited OPSD seed archives'
while ! [[ -e "$arm_a/AUDIT_COMPLETE" && -e "$arm_b/AUDIT_COMPLETE" ]]; do
  sleep 30
done
(cd "$arm_a" && sha256sum -c --quiet SHA256SUMS)
(cd "$arm_b" && sha256sum -c --quiet SHA256SUMS)

mkdir "$output"
env PYTHONPATH="$repo/scripts" "$repo/.venv/bin/python" "$comparator" \
  --arm "$arm_a/run/run.json" "$arm_a/run/protocol.json" \
  --arm "$arm_b/run/run.json" "$arm_b/run/protocol.json" \
  --output "$output/comparison.json"
cp --reflink=auto "$plan" "$comparator" scripts/audit_qwen38_opsd_dev8.py "$output/"

python3 - "$output/comparison.json" "$output/summary.md" <<'PY'
import json
import sys
from pathlib import Path

comparison = json.load(open(sys.argv[1], encoding="utf-8"))
lines = [
    "# Qwen3.8 OPSD learning-curve pair result",
    "",
    f"Decision: `{comparison['screen_decision']['status']}`.",
    "",
    "| Step | Exact task observations | Exact row observations | Tasks/GPU-hour | Stable exact tasks |",
    "| ---: | ---: | ---: | ---: | --- |",
]
for step in ("0", "5", "15", "50"):
    row = comparison["aggregate"][step]
    stable = ", ".join(row["stable_exact_task_ids"]) or "none"
    lines.append(
        f"| {step} | {row['exact_task_observations']}/{row['possible_task_observations']} "
        f"| {row['exact_query_observations']}/{row['possible_query_observations']} "
        f"| {row['exact_tasks_per_gpu_hour']:.3f} | {stable} |"
    )
lines.extend(
    [
        "",
        "A consensus checkpoint remains a public-dev screening candidate. It is not an optimum claim,",
        "an OpenCode program-synthesis result, or evidence about the hidden Kaggle rerun.",
        "",
    ]
)
Path(sys.argv[2]).write_text("\n".join(lines), encoding="utf-8")
PY

find "$output" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -print0 \
  | sort -z | xargs -0 sha256sum >"$output/SHA256SUMS"
(cd "$output" && sha256sum -c --quiet SHA256SUMS)
touch "$output/AUDIT_COMPLETE"
say "immutable OPSD pair comparison complete: $output"
