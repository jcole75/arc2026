#!/usr/bin/env bash
set -euo pipefail

STAGE=/home/ubuntu/arc2026-staged/qwen38_opencode_cheap_first_low32k_smoke1_20260901
SOURCE=/home/ubuntu/arc2026
OUTPUT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_cheap_first_low32k_smoke1_gh200b_20260901
PLAN="$STAGE/docs/experiments/qwen38_opencode_cheap_first_low32k_smoke1_gh200b_plan_20260901.json"
CHALLENGES="$SOURCE/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS="$SOURCE/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"

test "$(sha256sum "$PLAN" | awk '{print $1}')" = 4e032763c429cb20fba36e7f70fd80ecfaab3dcb2ca72ad98319c0d3c4d87772
test "$(sha256sum "$STAGE/scripts/run_arc2_opencode_cheap_first_fallback_gate_v1.py" | awk '{print $1}')" = b6169b4c731dcdece62910692e531b88eebf4b6b7249a980508ccb628b313144
test "$(sha256sum "$STAGE/scripts/audit_arc2_opencode_cheap_first_fallback_gate_v1.py" | awk '{print $1}')" = 734b856f2e014046945709b23a13dfaef2f71e6160124745e3f2bfa9e31e543a
test "$(sha256sum "$STAGE/scripts/run_arc2_opencode_stateful_reveal_gate_v1.py" | awk '{print $1}')" = b44d77b84c86182097f718e1dd7794608348914aa614270bbb0a7df7fb84e468
test "$(sha256sum "$STAGE/scripts/eval_opencode_precommit_reconcile_arc2.py" | awk '{print $1}')" = 564e3884e092c6f4f236b0e2954d93aed6600366114e8a91ae5a3ce670d2b593
test "$(sha256sum "$STAGE/scripts/arc_eval_parse.py" | awk '{print $1}')" = 95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0
test "$(sha256sum "$STAGE/src/modules/opencode_arc_runner.py" | awk '{print $1}')" = e09f137d50507b35c05b899f1cf39bb17648576de787a4f945add2c276ffc386
test "$(sha256sum "$STAGE/src/modules/arc2_counterexample_reveal.py" | awk '{print $1}')" = b41ec8cd22f0e621b5b99aa58d0e374135ba7a011e594360747163cf148fbdfe
test "$(sha256sum "$STAGE/src/modules/arc_tools.py" | awk '{print $1}')" = 59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3
test "$(sha256sum "$CHALLENGES" | awk '{print $1}')" = 5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c
test "$(sha256sum "$SOLUTIONS" | awk '{print $1}')" = ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58
test "$(sha256sum /home/ubuntu/.opencode/bin/opencode | awk '{print $1}')" = ef8514274321679d97f1c7f2ad251890d7f073f2fca743859f379bff55085ac8
test "$(sha256sum /usr/bin/bwrap | awk '{print $1}')" = 76fd52a585b727b93ec1b32fd94579e371e0ef66b0cbd00a86ee3e5a776f6a4e
test ! -e "$OUTPUT"

cd "$STAGE"
/usr/bin/python3 -c 'import scripts.run_arc2_opencode_cheap_first_fallback_gate_v1'
test "$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_running\{/{print $2; exit}')" = 0.0
test "$(curl -fsS http://127.0.0.1:8000/metrics | awk '/^vllm:num_requests_waiting\{/{print $2; exit}')" = 0.0
export PYTHONDONTWRITEBYTECODE=1
timeout --signal=TERM --kill-after=60 420 \
  /usr/bin/python3 scripts/run_arc2_opencode_cheap_first_fallback_gate_v1.py \
  --challenges "$CHALLENGES" \
  --solutions "$SOLUTIONS" \
  --task-ids 8f215267 \
  --output-dir "$OUTPUT" \
  --base-url http://127.0.0.1:8000 \
  --model-id qwen38-nvfp4 \
  --opencode-bin /home/ubuntu/.opencode/bin/opencode \
  --bwrap-bin /usr/bin/bwrap \
  --context-size 65536 \
  --output-limit 32768 \
  --cheap-context-size 32768 \
  --cheap-output-limit 16384 \
  --cheap-variant low \
  --cheap-timeout 300 \
  --cheap-steps 4 \
  --fallback-variant xhigh \
  --fallback-timeout 1200 \
  --fallback-steps-per-pair 6 \
  --concurrency 1 \
  --cheap-only

/usr/bin/python3 scripts/audit_arc2_opencode_cheap_first_fallback_gate_v1.py \
  --root "$OUTPUT" --challenges "$CHALLENGES" --solutions "$SOLUTIONS" \
  --output "$OUTPUT/independent_audit.json"
solver="$OUTPUT/cheap_first_fallback/8f215267/cheap_workspace/solver.py"
stub_sha=aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c
test "$(sha256sum "$solver" | awk '{print $1}')" != "$stub_sha"
audit_sha=$(sha256sum "$OUTPUT/independent_audit.json" | awk '{print $1}')
printf '{"audit_sha256":"%s","solver_modified":true,"completed_unix":%s}\n' "$audit_sha" "$(date +%s)" >"$OUTPUT/AUDIT_COMPLETE"
(
  cd "$OUTPUT"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
chmod -R a-w "$OUTPUT"
