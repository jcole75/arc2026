"""
Tokenizer utilities module for ARC Prize 2025 solution.
Provides centralized tokenizer loading with configuration-based dropout settings.
"""

import os
import sys
import logging
from typing import Optional, Dict, Any

from transformers import (
    AutoTokenizer,
    T5Tokenizer,
    T5TokenizerFast
)

def load_tokenizer_with_fallback(model_path: str, mode: str = 'inference', **override_kwargs):
    return load_tokenizer(model_path, mode, **override_kwargs)
    

def load_tokenizer(model_path, mode: str = 'inference', **override_kwargs):
    """Attempt to load tokenizer with fallbacks"""
    try:
        return AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        print(f"Error loading AutoTokenizer: {e}")
        try:
            return T5Tokenizer.from_pretrained(model_path)
        except Exception as e:
            print(f"Error loading T5Tokenizer: {e}")
            try:
                return T5TokenizerFast.from_pretrained(model_path)
            except Exception as e:
                print(f"Error loading T5TokenizerFast: {e}")
                raise ValueError("Failed to load any tokenizer.")

# try:
#     from .config import MODEL_SETTINGS
# except ImportError:
#     # Fallback import for cases where relative imports don't work
#     try:
#         sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
#         from src.modules.config import MODEL_SETTINGS
#     except ImportError:
#         # Final fallback for direct execution
#         sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#         from config import MODEL_SETTINGS

# logger = logging.getLogger(__name__)

# def load_tokenizer(model_path: str, mode: str = 'inference', **override_kwargs) -> Optional[AutoTokenizer]:
#     """
#     Load tokenizer with configuration-based dropout settings and fallbacks.
    
#     Args:
#         model_path: Path to the model
#         mode: 'train' or 'inference' - determines which dropout config to use
#         **override_kwargs: Additional kwargs to override default settings
    
#     Returns:
#         Loaded tokenizer or None if all attempts fail
    
#     Raises:
#         ValueError: If no tokenizer can be loaded
#     """
#     # Find model-specific settings
#     model_specific_settings = None
#     for key in MODEL_SETTINGS:
#         if model_path == key or model_path in key or key in model_path:
#             model_specific_settings = MODEL_SETTINGS[key]
#             break
    
#     # Get dropout configuration for the specified mode
#     dropout_config = {'enabled': False, 'rate': 0.1}  # Default
#     if model_specific_settings:
#         tokenizer_dropout = model_specific_settings.get('general', {}).get('tokenizer_dropout', {})
#         if isinstance(tokenizer_dropout, dict):
#             dropout_config = tokenizer_dropout.get(mode, dropout_config)
#         else:
#             # Fallback for older config structure
#             dropout_config = model_specific_settings.get('tokenizer_dropout', {}).get(mode, dropout_config)
    
#     # Prepare tokenizer kwargs
#     sp_model_kwargs = {}
#     # if dropout_config.get('enabled', False) and dropout_config.get('rate') is not None:
#     #     sp_model_kwargs = {
#     #         "enable_sampling": True, 
#     #         "alpha": dropout_config['rate']
#     #     }
#     #     logger.info(f"Tokenizer BPE dropout enabled for {model_path} ({mode}) with rate: {dropout_config['rate']}")
#     #     print(f"Tokenizer BPE dropout enabled for {model_path} ({mode}) with rate: {dropout_config['rate']}")
    
#     # # Apply any override kwargs
#     # sp_model_kwargs.update(override_kwargs)
    
#     # Try loading with different tokenizer classes in order of preference
#     tokenizer_classes = [
#         (AutoTokenizer, {}), #'legacy': False
#         (T5Tokenizer, {}),
#         (T5TokenizerFast, {})
#     ]
    
#     for tokenizer_class, default_kwargs in tokenizer_classes:
#         try:
#             # Combine default kwargs with dropout settings
#             final_kwargs = {**default_kwargs, **sp_model_kwargs}
            
#             tokenizer = tokenizer_class.from_pretrained(model_path, **final_kwargs)
#             logger.info(f"Successfully loaded {tokenizer_class.__name__} for {model_path}")
#             return tokenizer
            
#         except Exception as e:
#             logger.debug(f"Failed to load {tokenizer_class.__name__} for {model_path}: {e}")
#             continue
    
#     # If all attempts failed
#     error_msg = f"Failed to load any tokenizer for {model_path}"
#     logger.error(error_msg)
#     raise ValueError(error_msg)

# def load_tokenizer_with_fallback(model_path: str, mode: str = 'inference', **override_kwargs) -> Optional[AutoTokenizer]:
#     """
#     Load tokenizer with graceful fallback that returns None instead of raising exception.
    
#     Args:
#         model_path: Path to the model
#         mode: 'train' or 'inference' - determines which dropout config to use
#         **override_kwargs: Additional kwargs to override default settings
    
#     Returns:
#         Loaded tokenizer or None if loading fails
#     """
#     try:
#         return load_tokenizer(model_path, mode, **override_kwargs)
#     except Exception as e:
#         logger.warning(f"Could not load tokenizer for {model_path}: {e}")
#         return None

# def get_tokenizer_config(model_path: str, mode: str = 'inference') -> Dict[str, Any]:
#     """
#     Get tokenizer configuration for a specific model and mode.
    
#     Args:
#         model_path: Path to the model
#         mode: 'train' or 'inference'
    
#     Returns:
#         Dictionary containing tokenizer configuration
#     """
#     # Find model-specific settings
#     model_specific_settings = None
#     for key in MODEL_SETTINGS:
#         if model_path == key or model_path in key or key in model_path:
#             model_specific_settings = MODEL_SETTINGS[key]
#             break
    
#     if not model_specific_settings:
#         return {'enabled': False, 'rate': 0.1}
    
#     tokenizer_dropout = model_specific_settings.get('general', {}).get('tokenizer_dropout', {})
#     if isinstance(tokenizer_dropout, dict):
#         return tokenizer_dropout.get(mode, {'enabled': False, 'rate': 0.1})
#     else:
#         # Fallback for older config structure
#         return model_specific_settings.get('tokenizer_dropout', {}).get(mode, {'enabled': False, 'rate': 0.1})