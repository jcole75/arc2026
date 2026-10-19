"""Scoped Transformers 5.5 Qwen conditional-checkpoint naming compatibility.

The native checkpoint already names text weights model.language_model.*.
Transformers 5.5 recursively applies qwen3_5_text's standalone text extraction
rename to this nested model, causing NF4 weights to miss their real modules.
Suppress only that extraction rule while loading this conditional wrapper.
"""
from contextlib import contextmanager

@contextmanager
def keep_multimodal_checkpoint_names():
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping,
    )
    from transformers.core_model_loading import WeightRenaming
    previous=get_checkpoint_conversion_mapping('qwen3_5_text')
    if previous is None:
        yield
        return
    probe='model.language_model.layers.0.mlp.up_proj.weight'
    retained=[]
    for rule in previous:
        if isinstance(rule,WeightRenaming) and rule.rename_source_key(probe)[0]=='model.layers.0.mlp.up_proj.weight':
            continue
        retained.append(rule)
    register_checkpoint_conversion_mapping('qwen3_5_text',retained,overwrite=True)
    try:
        yield
    finally:
        register_checkpoint_conversion_mapping('qwen3_5_text',previous,overwrite=True)
