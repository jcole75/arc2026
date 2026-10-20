"""Memory-hole (R-SWA) attention for HF training of Qwen3.5/3.6 hybrids, matching the patched vLLM decode (2026-10-20).

vLLM R-SWA (scripts/speed3090/patch_vllm030.py, ARC_RSWA_HEAD=0): a full-attention layer's query at position q sees key k
iff k <= q and (k < P or q - k < W), with P = the request's prompt length and W = config rswa_window. The Gated-DeltaNet
layers keep their full history. set_window(P, W) before a forward; set_window(None, None) = ordinary causal attention.
Registered as attn_implementation "arc_rswa" (mask creation is skipped: the function builds its own masks).
Implementation: exact, query chunks of CHUNK tokens, each attending to the union of the prompt and its window with a
small boolean mask through SDPA (memory O(CHUNK * (P + W + CHUNK)) per head).
"""
import torch
import torch.nn.functional as F

CTX = {"P": None, "W": None}
CHUNK = 2048


def set_window(P, W):
    CTX["P"], CTX["W"] = P, W


def window_mask(T, P, W, device):
    q = torch.arange(T, device=device)[:, None]; k = torch.arange(T, device=device)[None, :]
    return (k <= q) & ((k < P) | (q - k < W))


def arc_rswa_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """query [B, Hq, T, D], key/value [B, Hkv, T, D] -> ([B, T, Hq, D], None). Batch size 1 (no padding)."""
    B, Hq, T, D = query.shape
    rep = Hq // key.shape[1]
    if rep > 1:
        key = key.repeat_interleave(rep, dim=1); value = value.repeat_interleave(rep, dim=1)
    P, W = CTX["P"], CTX["W"]
    if W is None or T <= W:
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    outs = []
    for q0 in range(0, T, CHUNK):
        q1 = min(T, q0 + CHUNK)
        lo = max(0, q0 - W + 1)                        # earliest window key of this chunk's first query
        if lo <= P:
            kidx = torch.arange(0, q1, device=query.device)
        else:
            kidx = torch.cat([torch.arange(0, P, device=query.device), torch.arange(lo, q1, device=query.device)])
        qp = torch.arange(q0, q1, device=query.device)[:, None]; kp = kidx[None, :]
        m = (kp <= qp) & ((kp < P) | (qp - kp < W))
        outs.append(F.scaled_dot_product_attention(query[:, :, q0:q1], key[:, :, kidx], value[:, :, kidx],
                                                   attn_mask=m, scale=scaling))
    out = torch.cat(outs, dim=2)
    return out.transpose(1, 2).contiguous(), None


def register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface
    AttentionInterface.register("arc_rswa", arc_rswa_attention)
    AttentionMaskInterface.register("arc_rswa", lambda *a, **k: None)
