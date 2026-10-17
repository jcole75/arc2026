"""Overlay vLLM PR #60149 (Dory) onto the vLLM 0.30.0 image: copy two new modules, register the arch/config."""
import shutil, sys
sp = "/usr/local/lib/python3.12/dist-packages/vllm"
shutil.copy("/ov/vllm_model_executor_models_dory.py", f"{sp}/model_executor/models/dory.py")
shutil.copy("/ov/vllm_transformers_utils_configs_dory.py", f"{sp}/transformers_utils/configs/dory.py")
def insert_after(path, anchor, line):
    src = open(path).read()
    if line.strip() in src:
        return
    if src.count(anchor) != 1:
        sys.exit(f"anchor not unique in {path}: {anchor!r}")
    open(path, "w").write(src.replace(anchor, anchor + line, 1))
insert_after(f"{sp}/model_executor/models/registry.py", '    "DeepseekV2ForCausalLM": ("deepseek_v2", "DeepseekV2ForCausalLM"),\n',
             '    "DoryForCausalLM": ("dory", "DoryForCausalLM"),\n')
insert_after(f"{sp}/transformers_utils/config.py", '    deepseek_vl_v2="DeepseekVLV2Config",\n', '    dory="DoryConfig",\n')
insert_after(f"{sp}/transformers_utils/configs/__init__.py", '    "DeepseekVLV2Config": "vllm.transformers_utils.configs.deepseek_vl2",\n',
             '    "DoryConfig": "vllm.transformers_utils.configs.dory",\n')
insert_after(f"{sp}/transformers_utils/configs/__init__.py", '    "DeepseekVLV2Config",\n', '    "DoryConfig",\n')
print("DORY_PATCH_OK")
