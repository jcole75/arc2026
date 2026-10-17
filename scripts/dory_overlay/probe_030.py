import re, sys, importlib.util
sp = "/usr/local/lib/python3.12/dist-packages/vllm"
for f, pat in (("model_executor/models/registry.py", r"DeepseekV2ForCausalLM|GptOssForCausalLM|\"DbrxForCausalLM\""),
               ("transformers_utils/config.py", r"deepseek_vl_v2=|_CONFIG_REGISTRY|dbrx="),
               ("transformers_utils/configs/__init__.py", r"DeepseekVLV2Config|\"DbrxConfig\"|__all__")):
    src = open(f"{sp}/{f}").read().splitlines()
    hits = [(i + 1, l) for i, l in enumerate(src) if re.search(pat, l)]
    print("==", f, len(src), "lines")
    for h in hits[:6]:
        print("  ", h[0], h[1][:120])
try:
    from vllm.reasoning import ReasoningParserManager as M
    names = sorted(getattr(M, "reasoning_parsers", {}).keys())
    print("parsers:", [n for n in names if "nemotron" in n or "qwen" in n], len(names))
except Exception as e:
    print("parser list err", e)
for name, path in (("vllm.transformers_utils.configs.dory", "/ov/vllm_transformers_utils_configs_dory.py"),
                   ("vllm.model_executor.models.dory", "/ov/vllm_model_executor_models_dory.py")):
    try:
        spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m; spec.loader.exec_module(m); print("import OK", name)
    except Exception as e:
        print("import FAIL", name, type(e).__name__, str(e)[:300])
