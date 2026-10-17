import runpy; runpy.run_path("/ov/dory_patch.py")
from vllm.transformers_utils.config import get_config
c = get_config("/models/dory", trust_remote_code=False)
print("config", type(c).__name__, c.n_recurrent_loops, c.recurrent_kv_cache_mode, c.num_hidden_layers)
from vllm.model_executor.models.registry import ModelRegistry
print("arch", ModelRegistry.resolve_model_cls(["DoryForCausalLM"])[0].__name__)
print("rope", {k: (v.get("rope_theta") if isinstance(v, dict) else v) for k, v in c.rope_parameters.items()}, "saved", getattr(c, "_arc2_rope_theta", None))
