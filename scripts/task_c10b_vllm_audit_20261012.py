"""Load-time diagnostics only: no change to forward, quantization, or weights."""
import json


def audit(model, role, config):
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    parallel = getattr(config, "parallel_config", None)
    print("C10B_MODEL " + json.dumps({"role": role, "type": type(model).__name__,
        "tp_world": get_tensor_model_parallel_world_size(), "tp_rank": get_tensor_model_parallel_rank(),
        "configured_tp": getattr(parallel, "tensor_parallel_size", None),
        "configured_dp": getattr(parallel, "data_parallel_size", None)}, sort_keys=True), flush=True)
    seen = set()
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is None:
            continue
        scheme = getattr(method, "scheme", None)
        kernel = getattr(scheme, "kernel", None) or getattr(method, "kernel", None)
        category = ("linear_attn" if "linear_attn" in name else "full_attn" if "self_attn" in name
                    else "lm_head" if "lm_head" in name else "mlp" if "mlp" in name else "other")
        weight = getattr(module, "weight", None)
        if weight is None:
            weight = getattr(module, "weight_packed", None)
        row = {"role": role, "tp_world": get_tensor_model_parallel_world_size(),
               "tp_rank": get_tensor_model_parallel_rank(), "category": category, "name": name,
               "module": type(module).__name__, "method": type(method).__name__,
               "scheme": type(scheme).__name__ if scheme is not None else None,
               "kernel": type(kernel).__name__ if kernel is not None else None,
               "weight_shape": list(weight.shape) if weight is not None else None,
               "weight_dtype": str(weight.dtype) if weight is not None else None}
        signature = (category, row["module"], row["method"], row["scheme"], row["kernel"],
                     tuple(row["weight_shape"] or []), row["weight_dtype"])
        if signature not in seen:
            seen.add(signature)
            print("C10B_LINEAR " + json.dumps(row, sort_keys=True), flush=True)


def install():
    # 0.30's image selects V2 by default. Hook the common loader used by both
    # runner generations, rather than the legacy runner/proposer methods.
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    original = BaseModelLoader.load_model
    def load(self, vllm_config, model_config, prefix=""):
        model = original(self, vllm_config, model_config, prefix)
        role = "drafter" if "MTP" in type(model).__name__ or prefix.startswith("mtp") else "target"
        audit(model, role, vllm_config)
        if role == "drafter":
            speculative = getattr(vllm_config, "speculative_config", None)
            print("C10B_DRAFT_CONFIG " + json.dumps({
                "num_speculative_tokens": getattr(speculative, "num_speculative_tokens", None),
                "quantization": getattr(model_config, "quantization", None)}, sort_keys=True), flush=True)
        return model
    BaseModelLoader.load_model = load
    print("C10B_LOAD_AUDIT_INSTALLED", flush=True)
