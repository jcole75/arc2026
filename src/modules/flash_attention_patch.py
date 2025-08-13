"""
Optimized Attention monkey patch for T5 models.

This module provides Flash Attention and PyTorch SDPA support for T5 models by monkey patching
the attention mechanism. It's designed to work without modifying the transformers
library source code.

Supports multiple attention backends:
1. Flash Attention 2 (flash-attn library) - Best performance, requires compatible GPU
2. PyTorch SDPA (Scaled Dot Product Attention) - Built-in PyTorch, broader compatibility  
3. Standard Attention - Fallback for all cases

Based on research from:
- flashT5 (https://github.com/catie-aq/flashT5)
- Flash Attention implementations for other transformer models
- Official flash-attn library usage patterns
- PyTorch SDPA documentation

Requirements:
- PyTorch 2.0+ (for SDPA support)
- For Flash Attention: flash-attn package + CUDA-compatible GPU (Ampere+)
- Models should be in fp16 or bf16 precision for best performance
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
import warnings
import logging

logger = logging.getLogger(__name__)

# Global flags for one-time logging to avoid spam
_logged_dtype_warning = False
_logged_flash_attention_success = False

# Global flags to track available attention backends
FLASH_ATTENTION_AVAILABLE = None  # Use None to indicate not yet checked
FLASH_ATTENTION_VERSION = None

# Flash Attention function storage
_flash_attn_func = None
_flash_attn_varlen_func = None
_flash_attn_padding = None

def _lazy_import_flash_attention():
    """Lazy import of flash attention to avoid transformers conflicts."""
    global FLASH_ATTENTION_AVAILABLE, FLASH_ATTENTION_VERSION
    global _flash_attn_func, _flash_attn_varlen_func, _flash_attn_padding
    
    if FLASH_ATTENTION_AVAILABLE is not None:
        return FLASH_ATTENTION_AVAILABLE
    
    # Check for environment variables that disable flash attention
    if os.environ.get('DISABLE_FLASH_ATTENTION', '').lower() in ['1', 'true', 'yes']:
        logger.info("Flash Attention disabled by DISABLE_FLASH_ATTENTION environment variable")
        FLASH_ATTENTION_AVAILABLE = False
        return False
    
    try:
        # First test if transformers can be imported to avoid conflicts
        try:
            import transformers
            logger.debug(f"Transformers import test successful (version: {transformers.__version__})")
        except Exception as transform_error:
            logger.warning(f"Transformers import failed during Flash Attention setup: {transform_error}")
            logger.info("Disabling Flash Attention due to transformers import conflict")
            FLASH_ATTENTION_AVAILABLE = False
            return False
        
        # Try to import flash attention functions
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input
        
        _flash_attn_func = flash_attn_func
        _flash_attn_varlen_func = flash_attn_varlen_func
        _flash_attn_padding = {
            'index_first_axis': index_first_axis,
            'pad_input': pad_input, 
            'unpad_input': unpad_input
        }
        
        FLASH_ATTENTION_AVAILABLE = True
        
        # Try to get version info
        try:
            import flash_attn
            FLASH_ATTENTION_VERSION = getattr(flash_attn, '__version__', 'unknown')
        except:
            FLASH_ATTENTION_VERSION = 'unknown'
            
        logger.info(f"Flash Attention lazy import successful, version: {FLASH_ATTENTION_VERSION}")
        return True
        
    except ImportError as e:
        logger.warning(f"Flash Attention not available: {e}")
        logger.info("To install flash-attn: pip install flash-attn --no-build-isolation")
        FLASH_ATTENTION_AVAILABLE = False
        return False
        
    except Exception as e:
        # Catch any other errors (like compatibility issues)
        logger.warning(f"Flash Attention could not be loaded due to compatibility issue: {e}")
        logger.info("Flash Attention will be disabled due to import conflicts")
        logger.info("You can also set DISABLE_FLASH_ATTENTION=1 to skip this check entirely")
        FLASH_ATTENTION_AVAILABLE = False
        return False


def check_optimized_attention_requirements():
    """Check which optimized attention backends are available."""
    print(f"Checking optimized attention requirements...")
    
    # Check Flash Attention
    flash_available = _lazy_import_flash_attention()
    print(f"  Flash Attention: {flash_available}")
    
    
    if flash_available:
        print(f"  ✓ Flash Attention available (version: {FLASH_ATTENTION_VERSION})")
    else:
        print(f"  ❌ Flash Attention not available")
        
    
    if not flash_available:
        print(f"  ⚠ No optimized attention backends available, will use standard attention")
        return False, "No optimized attention backends available"
    
    # For Flash Attention, check additional CUDA and GPU requirements
    if flash_available:
        if not torch.cuda.is_available():
            print(f"  ⚠ CUDA not available - Flash Attention disabled")
            flash_available = False
        else:
            print(f"  ✓ CUDA is available for Flash Attention")
            
            # Check GPU compute capability (Flash Attention requires Ampere or newer)
            major, minor = torch.cuda.get_device_capability()
            print(f"  GPU compute capability: {major}.{minor}")
            if major < 8:  # Ampere is compute capability 8.0+
                print(f"  ⚠ GPU compute capability {major}.{minor} < 8.0 - Flash Attention disabled")
                flash_available = False
            else:
                print(f"  ✓ GPU compute capability {major}.{minor} >= 8.0 (Flash Attention compatible)")
    
    # Determine which backend to prefer
    if flash_available:
        print(f"  ✓ Flash Attention is the preferred backend")
        return True, "Flash Attention requirements satisfied"
    else:
        print(f"  ❌ No optimized attention backends available")
        return False, "No optimized attention backends available"


def flash_attention_forward(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_bias: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """
    Flash Attention forward pass for T5-style attention.
    
    Args:
        query_states: Query tensor [batch_size, seq_len, num_heads, head_dim]
        key_states: Key tensor [batch_size, seq_len, num_heads, head_dim]  
        value_states: Value tensor [batch_size, seq_len, num_heads, head_dim]
        attention_mask: Optional attention mask
        position_bias: T5-style relative position bias (not fully supported yet)
        dropout_p: Dropout probability
        is_causal: Whether to use causal masking
        scale: Attention scale factor
        
    Returns:
        Attention output tensor
    """
    batch_size, seq_len, num_heads, head_dim = query_states.shape
    
    # Flash attention expects [batch_size, seq_len, num_heads, head_dim]
    # This is already the correct format for our inputs
    
    # Handle attention mask - convert to flash attention format if needed
    if attention_mask is not None:
        # For now, we'll fall back to standard attention if there's a complex mask
        # TODO: Implement proper mask handling for flash attention
        if attention_mask.dim() > 2:
            logger.debug("Complex attention mask detected, falling back to standard attention")
            return None
    
    # Handle position bias - T5's relative position encoding
    if position_bias is not None:
        logger.debug("Position bias detected, falling back to standard attention (T5 relative position encoding not yet supported)")
        return None
    
    try:
        # Ensure flash attention is available and imported  
        if not _lazy_import_flash_attention():
            logger.debug("Flash attention not available, returning None for fallback")
            return None
            
        # Use flash attention
        # Note: flash_attn_func expects input in format [batch_size, seq_len, num_heads, head_dim]
        logger.debug(f"✓ Executing Flash Attention (seq_len={query_states.shape[1]}, num_heads={query_states.shape[2]}, head_dim={query_states.shape[3]})")
        output = _flash_attn_func(
            query_states,
            key_states, 
            value_states,
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=is_causal,
        )
        
        logger.debug("✓ Flash Attention computation completed successfully")
        return output
        
    except Exception as e:
        logger.warning(f"⚠ Flash Attention computation failed: {e}")
        logger.debug("Returning None to trigger fallback to standard attention")
        return None




def create_t5_optimized_attention_forward(original_forward):
    """
    Create an optimized attention forward function for T5 attention.
    
    This wraps the original attention forward method and tries to use optimized attention
    backends in this order of preference:
    1. Flash Attention 2 (if available and requirements met)
    2. Standard attention (fallback)
    """
    
    def optimized_attention_t5_forward(
        self,
        hidden_states,
        mask=None,
        key_value_states=None,
        position_bias=None,
        past_key_value=None,
        layer_head_mask=None,
        query_length=None,
        use_cache=False,
        output_attentions=False,
        cache_position=None,
        **kwargs
    ):
        """
        T5 Attention forward with optimized attention backend support.
        """
        # Check available backends
        flash_available = _lazy_import_flash_attention()
        
        # Determine which backend to use
        prefer_flash = (
            flash_available and 
            hasattr(self, '_use_flash_attention') and 
            self._use_flash_attention and
            not output_attentions and  # Flash attention doesn't return attention weights
            hidden_states.dtype in [torch.float16, torch.bfloat16]  # Flash attention requires fp16/bf16
        )
        
        use_optimized_attention = prefer_flash
        
        if not use_optimized_attention:
            # Log why optimized attention is not being used
            if not flash_available:
                logger.debug("Using standard attention: No optimized backends available")
            elif not (hasattr(self, '_use_flash_attention') and self._use_flash_attention):
                logger.debug("Using standard attention: Flash Attention disabled for this layer")
            elif output_attentions:
                logger.debug("Using standard attention: output_attentions=True (incompatible with Flash Attention)")
            elif hidden_states.dtype not in [torch.float16, torch.bfloat16]:
                global _logged_dtype_warning
                if not _logged_dtype_warning:
                    logger.info(f"Using standard attention: dtype {hidden_states.dtype} not supported by Flash Attention (requires fp16/bf16)")
                    logger.info("This message will only be shown once per session")
                    _logged_dtype_warning = True
            
            # Use original attention implementation
            return original_forward(
                self, hidden_states, mask, key_value_states, position_bias,
                past_key_value, layer_head_mask, query_length, use_cache, output_attentions,
                cache_position, **kwargs
            )
        
        # Try Flash Attention
        backend_name = "Flash Attention"
        global _logged_flash_attention_success
        if not _logged_flash_attention_success:
            logger.info(f"✓ Using {backend_name} for attention computation (batch_size={hidden_states.shape[0]}, seq_len={hidden_states.shape[1]})")
            logger.info(f"{backend_name} is active - subsequent uses will be logged at debug level")
            _logged_flash_attention_success = True
        else:
            logger.debug(f"Using {backend_name} (batch_size={hidden_states.shape[0]}, seq_len={hidden_states.shape[1]})")
        
        try:
            batch_size, seq_len = hidden_states.shape[:2]
            
            # Get query, key, value from the original method's logic
            # We need to replicate some of the original logic here
            is_cross_attention = key_value_states is not None
            
            # Compute query
            query_states = self.q(hidden_states)
            
            # Compute key and value  
            if is_cross_attention:
                key_states = self.k(key_value_states)
                value_states = self.v(key_value_states)
            else:
                key_states = self.k(hidden_states)
                value_states = self.v(hidden_states)
            
            # Reshape for multi-head attention
            query_states = query_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
            key_states = key_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)  
            value_states = value_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
            
            # Transpose back for flash attention format [batch, seq_len, num_heads, head_dim]
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            
            # Calculate scale
            scale = 1.0 / (self.key_value_proj_dim ** 0.5)
            
            # Try Flash Attention
            attn_output = flash_attention_forward(
                query_states,
                key_states,
                value_states,
                attention_mask=mask,
                position_bias=position_bias,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,  # T5 is not causal
                scale=scale,
            )
            
            if attn_output is None:
                # Flash Attention failed, fall back to standard attention
                logger.warning(f"⚠ {backend_name} failed (unsupported input), falling back to standard attention")
                return original_forward(
                    self, hidden_states, mask, key_value_states, position_bias,
                    past_key_value, layer_head_mask, query_length, use_cache, output_attentions,
                    cache_position, **kwargs
                )
            
            # Reshape output back to expected format
            attn_output = attn_output.transpose(1, 2)  # Back to [batch, num_heads, seq_len, head_dim]
            attn_output = attn_output.contiguous().view(batch_size, seq_len, self.inner_dim)
            
            # Apply output projection
            attn_output = self.o(attn_output)
            
            # Return in the expected format - T5 expects (attn_output, present_key_value, position_bias)
            if use_cache:
                outputs = (attn_output, past_key_value, position_bias)
            else:
                outputs = (attn_output, None, position_bias)
            
            return outputs
            
        except Exception as e:
            logger.warning(f"⚠ Optimized attention implementation failed with error: {e}")
            logger.info("Falling back to standard attention implementation")
            # Fall back to original implementation
            return original_forward(
                self, hidden_states, mask, key_value_states, position_bias,
                past_key_value, layer_head_mask, query_length, use_cache, output_attentions,
                cache_position, **kwargs
            )
    
    return optimized_attention_t5_forward


def apply_optimized_attention_to_t5_model(model, config_dict: Optional[dict] = None):
    """
    Apply Flash Attention monkey patch to a T5 model.
    
    This function enables Flash Attention if available and enabled.
    
    Args:
        model: T5 model instance (T5ForConditionalGeneration, etc.)
        config_dict: Configuration dictionary with attention settings
        
    Returns:
        bool: True if successfully applied, False otherwise
    """
    if config_dict is None:
        config_dict = {}
    
    # Check which backends are requested
    flash_config = config_dict.get('flash_attention', {})
    
    enable_flash_attention = flash_config.get('enabled', False)
    
    can_use_optimized, reason = check_optimized_attention_requirements()
    
    if not can_use_optimized:
        logger.warning(f"Cannot apply optimized attention: {reason}")
        print(f"Optimized attention cannot be enabled: {reason}")  # Also print for training worker visibility
        return False
    
    if not enable_flash_attention:
        logger.info("Flash Attention disabled by configuration")
        return False
    
    try:
        # Import the specific T5 attention class
        from transformers.models.t5.modeling_t5 import T5Attention
        
        # Store original forward if not already stored
        if not hasattr(T5Attention, '_original_forward'):
            T5Attention._original_forward = T5Attention.forward
        
        # Apply optimized attention patch
        T5Attention.forward = create_t5_optimized_attention_forward(T5Attention._original_forward)
        
        # Mark all attention modules in the model with Flash Attention
        attention_module_count = 0
        flash_enabled_count = 0
        
        for module in model.modules():
            if isinstance(module, T5Attention):
                attention_module_count += 1
                
                # Enable Flash Attention if requested and available
                if enable_flash_attention and _lazy_import_flash_attention():
                    module._use_flash_attention = True
                    flash_enabled_count += 1
                else:
                    module._use_flash_attention = False
        
        # Log what was enabled
        if flash_enabled_count > 0:
            logger.info(f"✓ Successfully enabled Flash Attention: {flash_enabled_count} modules")
            logger.info("Flash Attention will be used when conditions are met (fp16/bf16, no output_attentions, etc.)")
            return True
        else:
            logger.warning("Flash Attention could not be enabled")
            return False
        
    except Exception as e:
        logger.error(f"Failed to apply optimized attention to T5 model: {e}")
        return False


# Backward compatibility alias
def apply_flash_attention_to_t5_model(model, enable_flash_attention: bool = True):
    """
    Backward compatibility wrapper for apply_optimized_attention_to_t5_model.
    
    Args:
        model: T5 model instance
        enable_flash_attention: Whether to enable Flash Attention
        
    Returns:
        bool: True if successfully applied, False otherwise
    """
    config_dict = {
        'flash_attention': {'enabled': enable_flash_attention}
    }
    return apply_optimized_attention_to_t5_model(model, config_dict)


def remove_flash_attention_from_t5_model(model):
    """
    Remove Flash Attention monkey patch from a T5 model.
    
    Args:
        model: T5 model instance
    """
    try:
        from transformers.models.t5.modeling_t5 import T5Attention
        
        # Restore original forward if it exists
        if hasattr(T5Attention, '_original_forward'):
            T5Attention.forward = T5Attention._original_forward
            delattr(T5Attention, '_original_forward')
        
        # Remove Flash Attention flag from all attention modules
        for module in model.modules():
            if isinstance(module, T5Attention):
                if hasattr(module, '_use_flash_attention'):
                    delattr(module, '_use_flash_attention')
                if hasattr(module, '_use_sdpa'):
                    delattr(module, '_use_sdpa')
        
        logger.info("Successfully removed Flash Attention from T5 model")
        
    except Exception as e:
        logger.error(f"Failed to remove Flash Attention from T5 model: {e}")


def get_flash_attention_info():
    """Get information about Flash Attention availability and status."""
    can_use_optimized, reason = check_optimized_attention_requirements()
    
    return {
        'flash_attention_available': FLASH_ATTENTION_AVAILABLE,
        'flash_attention_version': FLASH_ATTENTION_VERSION,
        'can_use_optimized': can_use_optimized,
        'reason': reason,
        'cuda_available': torch.cuda.is_available(),
        'gpu_compute_capability': torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
    }


# Utility function for easy integration
def enable_flash_attention_for_model(model, config_dict: Optional[dict] = None):
    """
    Easy utility to enable Flash Attention for a model.
    
    Args:
        model: The model to modify
        config_dict: Configuration dictionary with attention settings
        
    Returns:
        bool: True if Flash Attention was successfully enabled
    """
    if config_dict is None:
        config_dict = {}
    
    flash_attention_config = config_dict.get('flash_attention', {})
    flash_enabled = flash_attention_config.get('enabled', False)
    
    if not flash_enabled:
        logger.info("Flash Attention disabled in configuration")
        return False
    
    # Get model type from config or detect
    model_type = config_dict.get('model_type', 'seq2seq')
    
    # Only apply to T5/seq2seq models for now
    if model_type != 'seq2seq':
        logger.info(f"Flash Attention not supported for model type: {model_type}")
        return False
    
    # Check if model is in appropriate precision
    model_dtype = next(model.parameters()).dtype
    if model_dtype not in [torch.float16, torch.bfloat16]:
        logger.warning(f"Model dtype {model_dtype} may not be optimal for Flash Attention (prefer fp16/bf16)")
    
    # Use the Flash Attention function
    final_config = {
        'flash_attention': {'enabled': flash_enabled},
        'model_type': model_type
    }
    
    return apply_optimized_attention_to_t5_model(model, final_config)