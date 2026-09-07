#!/usr/bin/env bash
set -euo pipefail
cd /home/jcole75/arc2026
probe_root=/media/jcole75/8T/arc2026-runs/drm_memory_stablemax_all_demo_dev6_20260905
export PYTHONDONTWRITEBYTECODE=1 DISABLE_COMPILE=1 WANDB_MODE=disabled
.venv/bin/python -u scripts/drm_memory_stablemax_comparison.py --root "$probe_root"
# Separate host-side scoring only after all generation has frozen.
.venv/bin/python scripts/drm_renoise_stability_probe.py score --root "$probe_root" --solutions /media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500/suite/solutions.json
cd "$probe_root"
find . -maxdepth 2 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
