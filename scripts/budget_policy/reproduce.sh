#!/usr/bin/env bash
# CPU-only offline replay; source data and artifacts remain outside Git.
set -euo pipefail
cd /home/jcole75/arc2026
c11_out=${1:-/media/jcole75/8T/arc2026-runs/task_c11_20261012}
test "$(findmnt -T /media/jcole75/8T/arc2026-runs -n -o TARGET)" = /media/jcole75/8T
test -f "$c11_out/remote/direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008/records.jsonl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m scripts.budget_policy.run --out "$c11_out" \
  --replicates 400 --screen-replicates 60 --inner-replicates 24
python3 -m scripts.budget_policy.supplement --out "$c11_out" \
  --replicates 400 --screen-replicates 60
python3 -m pytest -q tests/test_budget_policy.py tests/test_build_notebook_budget_policy.py \
  tests/test_build_notebook.py tests/test_build_notebook_no_nvarc.py tests/test_order_policy_sim.py
# Static check only: this does not write or push a notebook.
python3 scripts/build_notebook.py --no-nvarc --streams 24 --tier 32 --fp8-kv \
  --task-order prompt_tokens --dry-run \
  --compare notebooks/arc2026-27b-only-direct-chain-sg-n24-fp8kv-tier-v030-20261012.ipynb \
  > "$c11_out/builder_prompt_order_check.json"
git diff --check
python3 -m scripts.budget_policy.audit --out "$c11_out"
