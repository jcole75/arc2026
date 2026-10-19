"""Explicit, auditable kernel profiles for Qwen3.5-family RL replay."""
import os
import types


def chunk_moe_forward(layer, hidden_states, chunk_size=1024):
    """Evaluate token-independent MoE blocks in bounded pieces.

    The original block gates and applies experts independently for each token.
    Keep its exact implementation and autograd graph; only bound its temporary
    grouped-matmul workspace. The outer decoder checkpoint recomputes these
    chunks during backward without cutting the sequence or detaching tensors.
    """
    import torch
    original = layer._rlvr_original_moe_forward
    if hidden_states.shape[1] <= chunk_size:
        return original(hidden_states)
    return torch.cat(
        [original(part) for part in hidden_states.split(chunk_size, dim=1)], dim=1)


def configure_kernel_environment(profile):
    if profile not in ('native', 'torch_full', 'torch_segmented', 'delta_fp32_tf32x3'):
        raise ValueError('unknown training kernel profile: '+profile)
    if profile == 'delta_fp32_tf32x3':
        os.environ['TRITON_F32_DEFAULT'] = 'tf32x3'


def segmented_torch_delta(query, key, value, g, beta, chunk_size=64,
                          initial_state=None, output_final_state=False,
                          use_qk_l2norm_in_kernel=False):
    """Checkpoint recurrence segments without detaching state or losing history.

    Bound the backward triangular-solve workspace, which otherwise scales with
    all chunks at once. Segment boundaries align with the original chunk size.
    """
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    segment_size = (2048 // chunk_size) * chunk_size
    if segment_size < chunk_size:
        raise ValueError('unsupported recurrence chunk size')

    def block(q, k, v, gate, strength, state):
        return torch_chunk_gated_delta_rule(q, k, v, gate, strength,
            chunk_size=chunk_size, initial_state=state, output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)

    outputs, state = [], initial_state
    for start in range(0, query.shape[1], segment_size):
        stop = start + segment_size
        args = (query[:, start:stop], key[:, start:stop], value[:, start:stop],
                g[:, start:stop], beta[:, start:stop], state)
        output, state = checkpoint(block, *args, use_reentrant=False,
                                   preserve_rng_state=False) if torch.is_grad_enabled() else block(*args)
        outputs.append(output)
    return torch.cat(outputs, dim=1), state if output_final_state else None


def configure_training_kernels(model, profile):
    if profile == 'native':
        return {'profile':profile}
    if profile in ('torch_full', 'torch_segmented'):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as sparse
        families = ((dense.Qwen3_5GatedDeltaNet, dense.Qwen3_5RMSNormGated,
                     dense.torch_chunk_gated_delta_rule),
                    (sparse.Qwen3_5MoeGatedDeltaNet, sparse.Qwen3_5MoeRMSNormGated,
                     sparse.torch_chunk_gated_delta_rule))
        layers = 0
        for layer in model.modules():
            family = next(((norm_type, rule) for layer_type, norm_type, rule in families
                           if isinstance(layer, layer_type)), None)
            if family is None:
                continue
            norm_type, rule = family
            layer.causal_conv1d_fn = None
            norm = norm_type(layer.head_v_dim, eps=layer.layer_norm_epsilon)
            norm.weight = layer.norm.weight
            layer.norm = norm
            # The dense and MoE Torch recurrence implementations have identical
            # source in the pinned Transformers runtime. Model-gradient parity
            # and a real full-context backward remain mandatory acceptance gates.
            layer.chunk_gated_delta_rule = segmented_torch_delta if profile == 'torch_segmented' else rule
            layers += 1
        if not layers:
            raise RuntimeError('no compatible GatedDeltaNet layers found')
        moe_layers = 0
        for layer in model.modules():
            if not isinstance(layer, sparse.Qwen3_5MoeSparseMoeBlock):
                continue
            if not hasattr(layer, '_rlvr_original_moe_forward'):
                layer._rlvr_original_moe_forward = layer.forward
            if profile == 'torch_segmented':
                layer.forward = types.MethodType(chunk_moe_forward, layer)
            else:
                layer.forward = layer._rlvr_original_moe_forward
            moe_layers += 1
        return {'profile':profile, 'gated_delta_layers':layers,
                'delta_compute':'original Torch FP32 recurrence, BF16 output',
                'recurrence_checkpoint_segment_tokens':2048 if profile == 'torch_segmented' else None,
                'recurrent_state_detached':False,
                'moe_layers':moe_layers,
                'moe_token_chunk_size':1024 if profile == 'torch_segmented' and moe_layers else None,
                'convolution':'original Torch', 'normalization':'original Torch'}
    if profile != 'delta_fp32_tf32x3' or os.environ.get('TRITON_F32_DEFAULT') != 'tf32x3':
        raise ValueError('kernel precision must be configured before first execution')
    import triton.language as tl
    import fla.ops.gated_delta_rule.chunk_fwd as chunk_fwd
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    # Override the fused triangular solve's explicit TF32 setting as well as
    # the default used by other dot products. Keep parameters and optimizer IDs.
    chunk_fwd.SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32x3')

    def delta(query, key, value, **kwargs):
        dtype = query.dtype
        if kwargs.pop('use_qk_l2norm_in_kernel', False):
            query, key = q.l2norm(query, eps=1e-6), q.l2norm(key, eps=1e-6)
        kwargs['beta'] = kwargs['beta'].float()
        output, state = chunk_gated_delta_rule(query.float(), key.float(), value.float(),
                                              use_qk_l2norm_in_kernel=False, **kwargs)
        return output.to(dtype), state

    layers = 0
    for layer in model.modules():
        if isinstance(layer, q.Qwen3_5GatedDeltaNet):
            layer.causal_conv1d_fn = None
            norm = q.Qwen3_5RMSNormGated(layer.head_v_dim, eps=layer.layer_norm_epsilon)
            norm.weight = layer.norm.weight
            layer.norm = norm
            layer.chunk_gated_delta_rule = delta
            layers += 1
    if not layers:
        raise RuntimeError('no compatible GatedDeltaNet layers found')
    return {'profile':profile, 'gated_delta_layers':layers,
            'delta_compute':'FP32 inputs, TF32x3 matrix precision, BF16 output',
            'convolution':'original Torch', 'normalization':'original Torch',
            'qk_normalization':'original Torch before promotion to FP32'}
