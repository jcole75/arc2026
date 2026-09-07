#!/usr/bin/env bash
set -euo pipefail

STAGE=/home/ubuntu/arc2026-staged/qwen38_opencode_stateful_reveal_balanced4_retry3_20260901
SOURCE=/home/ubuntu/arc2026
OUTPUT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_stateful_reveal_balanced4_gh200b_20260901_retry3
PLAN="$STAGE/docs/experiments/qwen38_opencode_stateful_reveal_balanced4_gh200b_retry3_plan_20260901.json"
CHALLENGES="$SOURCE/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS="$SOURCE/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"

test "$(sha256sum "$PLAN" | awk '{print $1}')" = 31d506eb17ff613836ff59ea4b040565ba7530c68d48e2f0079cc7c8e9946022
test "$(sha256sum "$STAGE/scripts/run_arc2_opencode_stateful_reveal_gate_v1.py" | awk '{print $1}')" = d73e07eca49be1c2a162f190865f12ecd275984c5f788bc82f1c8492a4167068
test "$(sha256sum "$STAGE/scripts/audit_qwen38_opencode_stateful_reveal_gate_v1.py" | awk '{print $1}')" = e5c7084f534ead06783cb4160be8a63a2443e7046e4265ce1b7cdd9a3bf66749
test "$(sha256sum "$STAGE/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" = 564e3884e092c6f4f236b0e2954d93aed6600366114e8a91ae5a3ce670d2b593
test "$(sha256sum "$STAGE/scripts/arc_eval_parse.py" | awk '{print $1}')" = 95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0
test "$(sha256sum "$STAGE/src/modules/opencode_arc_runner.py" | awk '{print $1}')" = e09f137d50507b35c05b899f1cf39bb17648576de787a4f945add2c276ffc386
test "$(sha256sum "$STAGE/src/modules/arc2_counterexample_reveal.py" | awk '{print $1}')" = 39fff5cbaef93009f5e3c553611468424accac9c27c26fd6190ea2b5b33ddbbf
test "$(sha256sum "$STAGE/src/modules/arc_tools.py" | awk '{print $1}')" = 59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
test "$(sha256sum "$CHALLENGES" | awk '{print $1}')" = 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
test "$(sha256sum "$SOLUTIONS" | awk '{print $1}')" = ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58
test "$(sha256sum /home/ubuntu/.opencode/bin/opencode | awk '{print $1}')" = ef8514274321679d97f1c7f2ad251890d7f073f2fca743859f379bff55085ac8
test "$(sha256sum /usr/bin/bwrap | awk '{print $1}')" = 76fd52a585b727b93ec1b32fd94579e371e0ef66b0cbd00a86ee3e5a776f6a4e
test ! -e "$OUTPUT"

cd "$STAGE"
/usr/bin/python3 -c 'import scripts.run_arc2_opencode_stateful_reveal_gate_v1'

curl -fsS http://127.0.0.1:8000/v1/models | grep -q '"id":"qwen38-nvfp4"'
running=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running\{/{print $2; exit}')
waiting=$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_waiting\{/{print $2; exit}')
test "$running" = 0.0
test "$waiting" = 0.0

export PYTHONDONTWRITEBYTECODE=1
exec timeout --signal=TERM --kill-after=60 3600 \
  /usr/bin/python3 scripts/run_arc2_opencode_stateful_reveal_gate_v1.py \
  --challenges "$CHALLENGES" \
  --solutions "$SOLUTIONS" \
  --task-ids 2d0172a1,8f215267,4c416de3,581f7754 \
  --output-dir "$OUTPUT" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --opencode-variant xhigh \
  --context-size 65536 \
  --output-limit 32768 \
  --total-timeout 1200 \
  --steps-per-reveal 6 \
  --concurrency 4
