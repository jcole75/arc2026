#!/bin/bash
# Rehearse the FastMTP pipeline end to end on the 3090 with Qwen3.5-0.8B (plumbing check, not a quality test).
set -euxo pipefail
S=/media/jcole75/8T/arc2026-runs/fastmtp_rehearsal_3090; M=/home/jcole75/models/Qwen3.5-0.8B-2fc06364715b967f1860aea9cf38778875588b17
SV=/home/jcole75/speculators-env/bin; VV=/home/jcole75/vllm030-3090-env/bin; F=/home/jcole75/arc2026/scripts/fastmtp
export HF_HOME=/media/jcole75/8T/arc2026-cache/hf
CU=/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages/nvidia/cu13
VENV="env PATH=$VV:$CU/bin:$PATH CUDA_HOME=$CU LD_LIBRARY_PATH=$CU/lib NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK TRITON_CACHE_DIR=/media/jcole75/8T/arc2026-cache/vllm030-3090/triton"
$SV/python - <<'PY'
import gzip, json, random
random.seed(0)
words = open("/home/jcole75/arc2026/docs/OPERATING_GUIDANCE.md").read().split()
for i in range(6):
    txt = " ".join(random.choice(words) for _ in range(9000))
    json.dump({"messages": [{"role": "user", "content": f"task {i}"}], "reasoning": txt, "content": "[[1]]"},
              gzip.open(f"/media/jcole75/8T/arc2026-runs/fastmtp_rehearsal_3090/tr/t{i}_0_a1.json.gz", "wt"))
PY
$SV/python $F/traces_to_jsonl.py --tokenizer $M --traces $S/tr --out $S/rows.jsonl --max-len 8192 --window 4096
$SV/speculators prepare-data --model $M --data $S/rows.jsonl --output $S/prep --seq-length 8192 --overwrite
SPEC='{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[24]}}}'
KVT='{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"/media/jcole75/8T/arc2026-runs/fastmtp_rehearsal_3090/hs_raw"}}'
$VENV $VV/vllm serve $M --port 18090 --max-model-len 9000 --gpu-memory-utilization 0.6 --max-num-seqs 4 --speculative-config "$SPEC" --kv-transfer-config "$KVT" > $S/hs_server.log 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null || true' EXIT
until curl -sf http://127.0.0.1:18090/health >/dev/null; do sleep 5; kill -0 $SP; done
$SV/speculators generate-offline-data --preprocessed-data $S/prep --endpoint http://127.0.0.1:18090/v1 --output $S/hs --concurrency 2 --validate-outputs --max-consecutive-errors 3
kill $SP; wait $SP || true; trap - EXIT
$SV/python -m speculators.train --verifier-name-or-path $M --data-path $S/prep --hidden-states-path $S/hs --save-path $S/ckpt   --speculator-type mtp --num-speculative-steps 3 --target-layer-ids 24 --step-weight-beta 0.6 --epochs 1 --lr 1e-4 --total-seq-len 8192 --loss-implementation fused --on-missing raise
ls $S/ckpt
$SV/speculators stitch-mtp $S/ckpt/checkpoint_best $M --output-path $S/stitched
$SV/python $F/splice_mtp.py --source $S/stitched --target $M --out $S/spliced | head -4
$VENV $VV/vllm serve $S/spliced --port 18091 --max-model-len 4096 --gpu-memory-utilization 0.6 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' > $S/serve_spliced.log 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null || true' EXIT
until curl -sf http://127.0.0.1:18091/health >/dev/null; do sleep 5; kill -0 $SP; done
curl -s http://127.0.0.1:18091/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"$S/spliced\",\"prompt\":\"Count from 1 to 50:\",\"max_tokens\":200}" | head -c 300; echo
sleep 12; grep -i "acceptance" $S/serve_spliced.log | tail -2
echo REHEARSAL_OK
