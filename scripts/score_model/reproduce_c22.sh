#!/usr/bin/env bash
# Offline saved-record analysis only. No notebook build, GPU, network or solver.
set -euo pipefail
cd /home/jcole75/arc2026
c22_out=/media/jcole75/8T/arc2026-runs/task_c22_20261014
test "$(findmnt -T /media/jcole75/8T/arc2026-runs -n -o TARGET)" = /media/jcole75/8T
python3 -m scripts.score_model.c22 --replicates 500 --bootstraps 10000
python3 -m unittest tests.test_score_model_c22 -v
python3 -m unittest discover -s scripts/score_model -p 'test_*.py' -v
.venv/bin/python -m pytest -q tests/test_order_policy_sim.py
python3 -S -m scripts.score_model.c22_audit
cp scripts/score_model/reproduce_c22.sh "$c22_out/commands.sh"
git diff --check -- scripts/score_model/c22.py scripts/score_model/README.md \
  scripts/score_model/reproduce_c22.sh tests/test_score_model_c22.py \
  scripts/score_model/c22_audit.py \
  docs/experiments/task_c22_20261014.md
