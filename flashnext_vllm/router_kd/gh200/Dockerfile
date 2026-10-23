# ARC-3 router-KD image (research/router_kd_pilot_runbook.md): vLLM 0.30's aarch64 CUDA 13 torch + Triton, fla 0.5.2 (no deps, as ARC-2's
# arc/moeprune-train:v1), and the transformers release the router-KD code was tested with (5.18.0, qwen4_exp).  No flash_qla.
FROM vllm/vllm-openai:v0.30.0
RUN pip install --no-cache-dir --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 \
 && pip install --no-cache-dir transformers==5.18.0 pytest==9.1.1 \
 && python3 -c "import fla, torch, transformers, triton; from transformers.models.qwen4_exp import modeling_qwen4_exp; print('fla', fla.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__)" \
 && python3 -c "import importlib.util as u; assert u.find_spec('flash_qla') is None, 'flash_qla present: set FLA_FLASH_QLA=0'"
ENTRYPOINT []
