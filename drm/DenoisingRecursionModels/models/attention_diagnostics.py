"""Label-free attention-region features for DRM commitment diagnostics."""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def attention_region_features(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    prefix_tokens: int,
    query_chunk_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Aggregate post-RoPE attention into honest DRM regions.

    DRM compresses support demonstrations into task-prefix tokens. Query input
    and evolving output share grid positions and cannot be reported as
    separate regions. Returned head-averaged ``[batch, sequence]`` features
    are therefore support-prefix mass, grid mass, self mass, and normalized
    attention entropy. Grouped-query attention is supported.
    """

    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("query and key must have shape [batch, heads, sequence, dim]")
    if query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]:
        raise ValueError("query and key batch, sequence, and head dimensions must match")
    if query.shape[1] % key.shape[1]:
        raise ValueError("query head count must be divisible by key head count")
    sequence = query.shape[2]
    if not 0 <= prefix_tokens <= sequence:
        raise ValueError("prefix_tokens is outside the sequence")
    if query_chunk_size <= 0:
        raise ValueError("query_chunk_size must be positive")

    repeat = query.shape[1] // key.shape[1]
    expanded_key = key.repeat_interleave(repeat, dim=1).to(torch.float32)
    query_float = query.to(torch.float32)
    scale = 1.0 / math.sqrt(query.shape[-1])
    prefix_parts: list[torch.Tensor] = []
    self_parts: list[torch.Tensor] = []
    entropy_parts: list[torch.Tensor] = []
    log_sequence = math.log(max(sequence, 2))

    for start in range(0, sequence, query_chunk_size):
        stop = min(start + query_chunk_size, sequence)
        scores = torch.matmul(
            query_float[:, :, start:stop], expanded_key.transpose(-1, -2)
        ) * scale
        probabilities = torch.softmax(scores, dim=-1)
        if prefix_tokens:
            prefix_parts.append(
                probabilities[..., :prefix_tokens].sum(dim=-1).mean(dim=1)
            )
        else:
            prefix_parts.append(
                torch.zeros(
                    query.shape[0], stop - start,
                    device=query.device, dtype=torch.float32,
                )
            )
        relative = torch.arange(stop - start, device=query.device)
        absolute = torch.arange(start, stop, device=query.device)
        self_parts.append(
            probabilities[:, :, relative, absolute].mean(dim=1)
        )
        entropy_parts.append(
            (
                -(probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()
                  * probabilities).sum(dim=-1)
                / log_sequence
            ).mean(dim=1)
        )

    prefix_mass = torch.cat(prefix_parts, dim=-1)
    return {
        "support_prefix_mass": prefix_mass,
        "grid_mass": 1.0 - prefix_mass,
        "self_mass": torch.cat(self_parts, dim=-1),
        "attention_entropy": torch.cat(entropy_parts, dim=-1),
    }
