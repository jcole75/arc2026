import pytest
from src.modules.path_utils import clean_model_basename
from src.modules.consensus_synthesis import _infer_source
from src.modules import config

def test_clean_model_basename():
    # Local SFT paths
    assert clean_model_basename("/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139") == "qwen3_4b_grids15_sft139"
    
    # Kaggle nested paths
    assert clean_model_basename("/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1") == "qwen3_4b_grids15_sft139"
    assert clean_model_basename("/kaggle/input/qwen3_4b_grids15_sft139/Transformers/default/1") == "qwen3_4b_grids15_sft139"
    assert clean_model_basename("/kaggle/input/arc2026-codet5-large-v70-full-code-30k-350-p100/pytorch/unsloth/1") == "arc2026-codet5-large-v70-full-code-30k-350-p100"
    
    # Edge cases
    assert clean_model_basename("") == ""
    assert clean_model_basename(None) == ""
    
    # Non-digit but skip_set only
    assert clean_model_basename("/transformers/bfloat16") == "bfloat16" # Fallback if all parts in skip_set
    
    # Plain single character / numbers fallback
    assert clean_model_basename("1") == "1"


def test_infer_source_reinforced():
    # Test fallback classification on standard metadata
    assert _infer_source({"model_basename": "qwen3_4b_grids15_sft139"}) == "qwen"
    assert _infer_source({"model_basename": "arc2026-codet5-large"}) == "codet5"
    assert _infer_source({"model_basename": "t5gemma2_1b_longmix_chunk_0093"}) == "t5gemma"
    assert _infer_source({"model_basename": "unknown_model"}) == "unknown"
    
    # Mock config.MODEL_PATHS
    original_paths = list(config.MODEL_PATHS)
    try:
        config.MODEL_PATHS = [
            "/kaggle/input/qwen3_4b_grids15_sft139/transformers/bfloat16/1",
            "/kaggle/input/arc2026-codet5-large-v70-full-code-30k-350-p100/pytorch/unsloth/1"
        ]
        
        # Test inferring source from model_idx even when metadata fields are generic/missing
        metadata_qwen_generic = {
            "model_idx": 0,
            "model_basename": "1",
            "source_model": "1"
        }
        metadata_codet5_generic = {
            "model_idx": 1,
            "model_basename": "1",
            "source_model": "1"
        }
        
        assert _infer_source(metadata_qwen_generic) == "qwen"
        assert _infer_source(metadata_codet5_generic) == "codet5"
        
    finally:
        config.MODEL_PATHS = original_paths
