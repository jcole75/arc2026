# Dory overlay for vLLM 0.30.0 (2026-10-17)
Vendored from vLLM PR #60149 (`shan18:add-dory`, Apache-2.0): `vllm_model_executor_models_dory.py`,
`vllm_transformers_utils_configs_dory.py`. `dory_patch.py` copies them into the 0.30.0 image and registers the arch/config.
ARC-2 modifications (marked "ARC-2 overlay"): transformers 5.17 compatibility — bypass rope standardization (it hoists
rope_theta and nulls per-type values), add an "mlp" rope placeholder, default rope thetas so `to_diff_dict()`'s default
instance validates, and a `_arc2_rope` fallback in the model. Verified on CPU: DoryConfig loads, loops override works.
GH200 job: scripts/memhole/... (`dory_dev40_gh200_20261017.sh` on the GH200), queue entry q55c.
