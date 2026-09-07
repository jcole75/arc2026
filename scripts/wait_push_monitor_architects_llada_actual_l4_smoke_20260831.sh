#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jcole75/arc2026
STAGE=/media/jcole75/8T/arc2026-kaggle-staging/architects-llada-recursive-nvarc-v2-step16
UPLOAD_RECEIPT="$STAGE/UPLOAD_RECEIPT.json"
PUSH_RECEIPT="$ROOT/eval_out/architects_llada_actual_l4_smoke_push_receipt_20260831.json"
SLUG=jcole75/architects-llada-step16-positive2-actual-l4

deadline=$(( $(date +%s) + 10800 ))
while (( $(date +%s) < deadline )); do
    stage_state=$(systemctl --user show arc-stage-upload-kaggle-architects-llada-recursive-step16-20260831.service -p ActiveState -p Result --value 2>/dev/null | tr '\n' ' ')
    v23_status=$($ROOT/.venv/bin/python -m kaggle kernels status jcole75/opencode-qwen3-8-l4x4-v23-coverage 2>&1 || true)
    if [[ -f "$UPLOAD_RECEIPT" ]] && \
        [[ "$v23_status" =~ KernelWorkerStatus\.(COMPLETE|ERROR|FAILED|CANCELLED) ]]; then
        break
    fi
    printf '%s waiting package/v23: package=%s stage_service=%s v23=%s\n' \
        "$(date -u +%FT%TZ)" "$(test -f "$UPLOAD_RECEIPT" && printf ready || printf pending)" "$stage_state" "$v23_status"
    sleep 30
done

if [[ ! -f "$UPLOAD_RECEIPT" ]]; then
    echo "package upload receipt missing after wait" >&2
    exit 1
fi
v23_status=$($ROOT/.venv/bin/python -m kaggle kernels status jcole75/opencode-qwen3-8-l4x4-v23-coverage 2>&1)
if [[ ! "$v23_status" =~ KernelWorkerStatus\.(COMPLETE|ERROR|FAILED|CANCELLED) ]]; then
    echo "v23 did not reach a recognized terminal state after wait: $v23_status" >&2
    exit 1
fi
if [[ -f "$PUSH_RECEIPT" ]]; then
    echo "push receipt already exists; refusing duplicate" >&2
    exit 1
fi
existing_status=$(mktemp)
if $ROOT/.venv/bin/python -m kaggle kernels status "$SLUG" >"$existing_status" 2>&1; then
    echo "exact smoke slug already exists without local receipt; refusing duplicate" >&2
    cat "$existing_status" >&2
    rm -f "$existing_status"
    exit 1
fi
rm -f "$existing_status"

$ROOT/.venv/bin/python "$ROOT/scripts/push_architects_llada_actual_l4_smoke_kernel.py" \
    --authorized-smoke \
    --timeout 3600 \
    --min-remaining-gpu-hours 4.0

exec $ROOT/.venv/bin/python "$ROOT/scripts/monitor_audit_architects_llada_actual_l4_smoke_20260831.py"
