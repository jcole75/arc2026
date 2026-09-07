#!/usr/bin/env bash
set -Eeuo pipefail

export SPARK_GATE_BUNDLE=/home/ubuntu/arc2026-staged/spark-x25-nvarc-miss8-nothink-20260902
export SPARK_GATE_ROOT=/lambda/nfs/east-3/arc2026-drm/runs/spark_x25_nvarc93k_top2_miss8_nothink_c8_gh200b_20260902
export SPARK_GATE_PLAN="$SPARK_GATE_BUNDLE/docs/experiments/spark_x25_4b_nvarc93k_top2_miss8_nothink_plan_20260902.json"
export SPARK_GATE_SERVICE=arc-gh200b-spark-x25-nvarc-miss8-nothink-20260902.service
export SPARK_GATE_CONTAINER=spark-x25-nvarc-miss8-nothink-20260902
export SPARK_GATE_EXPECTED_PLAN_SHA=4fe3f4999519f1495b319092ba6b6a724ac4c1aa82279e053608ac67a8edcaa2
export SPARK_GATE_DISABLE_THINKING=1

exec "$SPARK_GATE_BUNDLE/scripts/launch_gh200b_spark_x25_nvarc_miss8_20260902.sh"
