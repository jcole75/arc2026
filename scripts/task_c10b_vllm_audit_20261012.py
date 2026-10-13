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
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    original_draft = SpecDecodeBaseProposer.load_model
    original_main = GPUModelRunner.load_model
    def draft(self, *args, **kwargs):
        result = original_draft(self, *args, **kwargs)
        audit(self.model, "drafter", self.vllm_config)
        print("C10B_DRAFT_CONFIG " + json.dumps({"num_speculative_tokens": self.num_speculative_tokens,
            "quantization": getattr(self.draft_model_config, "quantization", None),
            "draft_parallel_tp": getattr(getattr(self, "draft_parallel_config", None), "tensor_parallel_size", None)},
            sort_keys=True), flush=True)
        return result
    def main(self, *args, **kwargs):
        result = original_main(self, *args, **kwargs)
        audit(self.model, "target", self.vllm_config)
        return result
    SpecDecodeBaseProposer.load_model = draft
    GPUModelRunner.load_model = main
    print("C10B_LOAD_AUDIT_INSTALLED", flush=True)
