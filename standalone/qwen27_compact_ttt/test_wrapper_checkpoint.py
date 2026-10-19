"""Regression for conditional Qwen NF4 checkpoint names being flattened."""
import pytest
import torch
from standalone.qwen27_compact_ttt.wrapper_checkpoint import keep_multimodal_checkpoint_names


def test_nested_qwen_weight_names_remain_real_model_keys_and_restore_on_error():
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.conversion_mapping import get_model_conversion_mapping, get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightRenaming, rename_source_key
    config=Qwen3_5Config(
        text_config={'vocab_size':8,'hidden_size':64,'intermediate_size':128,
                     'num_hidden_layers':1,'num_attention_heads':8,'num_key_value_heads':2,
                     'head_dim':8,'layer_types':['full_attention']},
        vision_config={'depth':1,'hidden_size':16,'intermediate_size':32,'num_heads':4,
                       'out_hidden_size':64,'num_position_embeddings':16},
    )
    with torch.device('meta'):
        model=Qwen3_5ForConditionalGeneration(config)
    key='model.language_model.layers.0.mlp.up_proj.weight'
    assert key in model.state_dict()
    before=get_checkpoint_conversion_mapping('qwen3_5_text')
    old_names=[rule.rename_source_key(key)[0] for rule in before]
    with pytest.raises(RuntimeError,match='simulated load error'):
        with keep_multimodal_checkpoint_names():
            rules=[r for r in get_model_conversion_mapping(model) if isinstance(r,WeightRenaming)]
            renamed,_=rename_source_key(key,rules,[])
            assert renamed==key and renamed in model.state_dict()
            raise RuntimeError('simulated load error')
    assert [r.rename_source_key(key)[0] for r in get_checkpoint_conversion_mapping('qwen3_5_text')]==old_names
