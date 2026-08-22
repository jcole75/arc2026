from typing import Callable, Tuple
import einops
import math
import torch
from torch import nn
import torch.nn.functional as F

#try:
#    from flash_attn_interface import flash_attn_func  # type: ignore[import]
#except ImportError:
#    # Fallback to FlashAttention 2
#    from flash_attn import flash_attn_func  # type: ignore[import]
from torch.nn.functional import scaled_dot_product_attention

from models.common import trunc_normal_init_


CosSin = Tuple[torch.Tensor, torch.Tensor]


def _find_multiple(a, b):
    return (-(a // -b)) * b


def rotate_half(x: torch.Tensor):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [bs, seq_len, num_heads, head_dim]
    # cos, sin: [seq_len, head_dim]
    orig_dtype = q.dtype
    q = q.to(cos.dtype)
    k = k.to(cos.dtype)

    q_embed = (q * cos.unsqueeze(-2)) + (rotate_half(q) * sin.unsqueeze(-2))
    k_embed = (k * cos.unsqueeze(-2)) + (rotate_half(k) * sin.unsqueeze(-2))

    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


def _grid_rotary_cache(
    head_dim: int,
    grid_tokens: int,
    base: float,
    *,
    device=None,
) -> CosSin:
    """Build separable row/column RoPE in the existing split-half basis."""
    if head_dim % 4 != 0:
        raise ValueError(
            f"grid RoPE requires head_dim divisible by 4, got {head_dim}"
        )
    if grid_tokens <= 0:
        raise ValueError(f"grid_tokens must be positive, got {grid_tokens}")
    grid_side = int(grid_tokens**0.5)
    if grid_side * grid_side != grid_tokens:
        raise ValueError(f"grid_tokens must be square, got {grid_tokens}")
    if base <= 0:
        raise ValueError(f"rope_theta must be positive, got {base}")

    axis_dim = head_dim // 2
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, axis_dim, 2, dtype=torch.float32, device=device)
            / axis_dim
        )
    )
    positions = torch.arange(grid_side, dtype=torch.float32, device=device)
    rows = positions.repeat_interleave(grid_side)
    columns = positions.repeat(grid_side)
    pair_freqs = torch.cat(
        (
            torch.outer(rows, inv_freq),
            torch.outer(columns, inv_freq),
        ),
        dim=-1,
    )
    # ``rotate_half`` pairs the first and second halves, so each pair's angle
    # must appear once in both halves.
    embeddings = torch.cat((pair_freqs, pair_freqs), dim=-1)
    return embeddings.cos(), embeddings.sin()


def _flat_rotary_cache(
    head_dim: int,
    token_count: int,
    base: float,
    *,
    device=None,
) -> CosSin:
    """Build the existing flattened 1-D RoPE cache without a module."""

    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(
                0,
                head_dim,
                2,
                dtype=torch.float32,
                device=device,
            )
            / head_dim
        )
    )
    positions = torch.arange(
        token_count,
        dtype=torch.float32,
        device=device,
    )
    frequencies = torch.outer(positions, inv_freq)
    embeddings = torch.cat((frequencies, frequencies), dim=-1)
    return embeddings.cos(), embeddings.sin()


class CastedLinear(nn.Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool):
        super().__init__()
        # Truncated LeCun normal init
        self.weight = nn.Parameter(
            trunc_normal_init_(torch.empty((out_features, in_features)), std=1.0 / (in_features ** 0.5))
        )
        self.bias = None
        if bias:
            # Zero init bias
            self.bias = nn.Parameter(torch.zeros((out_features, )))

        # Nonpersistent, forward-only training perturbation. The owning
        # recurrent block refreshes this once per optimizer step; keeping the
        # sampled tensor here makes tied layer reuse coherent across every
        # recurrent call without mutating the learned parameter.
        self.register_buffer(
            "_training_weight_noise",
            torch.empty(0),
            persistent=False,
        )
        self._training_weight_noise_seed: int | None = None
        self._training_weight_noise_relative_std: float = 0.0

    @torch.no_grad()
    def set_training_weight_noise(
        self,
        *,
        relative_std: float,
        seed: int,
    ) -> None:
        """Cache one RMS-scaled Gaussian draw for coherent noisy training."""
        if not math.isfinite(relative_std) or relative_std < 0:
            raise ValueError("relative_std must be finite and nonnegative")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        if relative_std == 0:
            self._training_weight_noise = torch.empty(
                0,
                device=self.weight.device,
                dtype=torch.float32,
            )
            self._training_weight_noise_seed = None
            self._training_weight_noise_relative_std = 0.0
            return
        if (
            self._training_weight_noise_seed == seed
            and self._training_weight_noise_relative_std == relative_std
            and self._training_weight_noise.shape == self.weight.shape
            and self._training_weight_noise.device == self.weight.device
        ):
            return

        weight_float = self.weight.detach().to(torch.float32)
        weight_rms = weight_float.square().mean().sqrt()
        generator = torch.Generator(device=self.weight.device)
        generator.manual_seed(seed)
        self._training_weight_noise = torch.randn(
            self.weight.shape,
            device=self.weight.device,
            dtype=torch.float32,
            generator=generator,
        ).mul_(relative_std * weight_rms)
        self._training_weight_noise_seed = seed
        self._training_weight_noise_relative_std = relative_std

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(input.dtype)
        if self._training_weight_noise.numel() > 0:
            weight = weight + self._training_weight_noise.to(input.dtype)
        return F.linear(input, weight, bias=self.bias.to(input.dtype) if self.bias is not None else None)


class CastedEmbedding(nn.Module):
    def __init__(self,
                 num_embeddings: int,
                 embedding_dim: int,
                 init_std: float,
                 cast_to: torch.dtype):
        super().__init__()
        self.cast_to = cast_to

        # Truncated LeCun normal init
        self.embedding_weight = nn.Parameter(
            trunc_normal_init_(torch.empty((num_embeddings, embedding_dim)), std=init_std)
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.embedding(input, self.embedding_weight.to(self.cast_to))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings, base, device=None):
        super().__init__()

        # RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)

        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = nn.Buffer(emb.cos(), persistent=False)
        self.sin_cached = nn.Buffer(emb.sin(), persistent=False)

    def forward(self):
        return self.cos_cached, self.sin_cached


class Attention(nn.Module):
    def __init__(
        self,
        hidden_size,
        head_dim,
        num_heads,
        num_key_value_heads,
        causal=False,
        *,
        grid_rope_residual=False,
        grid_rope_fixed_mix=None,
        grid_rope_fixed_mode="raw",
        grid_rope_fixed_amplitude_power=1.0,
        grid_tokens=None,
        prefix_tokens=0,
        rope_theta=10000.0,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.output_size = head_dim * num_heads
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.causal = causal
        self.grid_rope_residual = grid_rope_residual
        self.grid_rope_fixed_mix = grid_rope_fixed_mix
        self.grid_rope_fixed_mode = grid_rope_fixed_mode
        self.grid_rope_fixed_amplitude_power = (
            grid_rope_fixed_amplitude_power
        )
        self.grid_tokens = grid_tokens
        self.prefix_tokens = prefix_tokens
        # Optional diagnostics-only access to post-RoPE Q/K tensors. Keeping
        # this disabled preserves the fused SDPA path for ordinary runs.
        self._attention_diagnostic_observer: Callable[
            [torch.Tensor, torch.Tensor, int], None
        ] | None = None

        self.qkv_proj = CastedLinear(self.hidden_size, (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim, bias=False)
        self.o_proj = CastedLinear(self.output_size, self.hidden_size, bias=False)

        if (
            self.grid_rope_residual
            and self.grid_rope_fixed_mix is not None
        ):
            raise ValueError(
                "learned and fixed grid RoPE interpolation are mutually "
                "exclusive"
            )
        if self.grid_rope_fixed_mix is not None and not (
            0 <= self.grid_rope_fixed_mix <= 1
        ):
            raise ValueError("grid_rope_fixed_mix must be between zero and one")
        if self.grid_rope_fixed_mode not in {
            "raw",
            "unit",
            "amplitude_1d",
        }:
            raise ValueError(
                "grid_rope_fixed_mode must be 'raw', 'unit', or "
                "'amplitude_1d'"
            )
        if (
            not math.isfinite(self.grid_rope_fixed_amplitude_power)
            or self.grid_rope_fixed_amplitude_power < 0
        ):
            raise ValueError(
                "grid_rope_fixed_amplitude_power must be finite and "
                "nonnegative"
            )
        if (
            self.grid_rope_fixed_mode != "amplitude_1d"
            and self.grid_rope_fixed_amplitude_power != 1
        ):
            raise ValueError(
                "a non-default grid_rope_fixed_amplitude_power requires "
                "amplitude_1d mode"
            )
        if (
            self.grid_rope_fixed_mix is None
            and self.grid_rope_fixed_mode != "raw"
        ):
            raise ValueError(
                "non-raw grid_rope_fixed_mode requires a fixed mix"
            )
        if (
            self.grid_rope_residual
            or self.grid_rope_fixed_mix is not None
        ):
            if grid_tokens is None:
                raise ValueError(
                    "grid_tokens is required when grid RoPE is enabled"
                )
            if prefix_tokens < 0:
                raise ValueError(
                    f"prefix_tokens must be non-negative, got {prefix_tokens}"
                )
            if num_heads % num_key_value_heads != 0:
                raise ValueError(
                    "grid RoPE requires num_heads divisible by "
                    f"num_key_value_heads, got {num_heads} and "
                    f"{num_key_value_heads}"
                )
            grid_cos, grid_sin = _grid_rotary_cache(
                head_dim=head_dim,
                grid_tokens=grid_tokens,
                base=rope_theta,
            )
            self.register_buffer(
                "_grid_rope_cos_cached",
                grid_cos,
                persistent=False,
            )
            self.register_buffer(
                "_grid_rope_sin_cached",
                grid_sin,
                persistent=False,
            )
            if self.grid_rope_fixed_mix is not None:
                flat_cos, flat_sin = _flat_rotary_cache(
                    head_dim=head_dim,
                    token_count=prefix_tokens + grid_tokens,
                    base=rope_theta,
                )
                fixed_cos, fixed_sin = self._select_fixed_grid_cache(
                    flat_cos[prefix_tokens:],
                    flat_sin[prefix_tokens:],
                    grid_cos,
                    grid_sin,
                )
                self.register_buffer(
                    "_fixed_grid_rope_cos_cached",
                    fixed_cos,
                    persistent=False,
                )
                self.register_buffer(
                    "_fixed_grid_rope_sin_cached",
                    fixed_sin,
                    persistent=False,
                )
            else:
                self._fixed_grid_rope_cos_cached = None
                self._fixed_grid_rope_sin_cached = None
            self.grid_rope_gate = (
                nn.Parameter(torch.zeros(num_heads))
                if self.grid_rope_residual
                else None
            )
        else:
            self._grid_rope_cos_cached = None
            self._grid_rope_sin_cached = None
            self._fixed_grid_rope_cos_cached = None
            self._fixed_grid_rope_sin_cached = None
            self.grid_rope_gate = None

    def set_attention_diagnostic_observer(
        self,
        observer: Callable[[torch.Tensor, torch.Tensor, int], None] | None,
    ) -> None:
        """Observe detached post-RoPE Q/K without changing model outputs."""

        if observer is not None and not callable(observer):
            raise TypeError("attention diagnostic observer must be callable")
        self._attention_diagnostic_observer = observer

    def _select_fixed_grid_cache(
        self,
        flat_cos: torch.Tensor,
        flat_sin: torch.Tensor,
        grid_cos: torch.Tensor,
        grid_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the selected fixed 1-D/2-D positional phasor control."""

        mix = self.grid_rope_fixed_mix
        if mix == 1:
            raw_cos, raw_sin = grid_cos, grid_sin
        elif mix == 0:
            raw_cos, raw_sin = flat_cos, flat_sin
        else:
            raw_cos = torch.lerp(flat_cos, grid_cos, mix)
            raw_sin = torch.lerp(flat_sin, grid_sin, mix)

        if self.grid_rope_fixed_mode == "raw":
            return raw_cos, raw_sin

        # Preserve exact endpoint controls. Recomputing the magnitude of a
        # rounded unit phasor can differ from one by a few ulps, which is
        # enough to perturb stochastic iterative decoding.
        if self.grid_rope_fixed_mode == "unit":
            if mix == 0:
                return flat_cos, flat_sin
            if mix == 1:
                return grid_cos, grid_sin

        magnitude = torch.sqrt(raw_cos.square() + raw_sin.square())
        if self.grid_rope_fixed_mode == "amplitude_1d":
            if (
                mix in {0, 1}
                or self.grid_rope_fixed_amplitude_power == 0
            ):
                magnitude = torch.ones_like(magnitude)
            elif self.grid_rope_fixed_amplitude_power != 1:
                magnitude = magnitude.pow(
                    self.grid_rope_fixed_amplitude_power
                )
            return flat_cos * magnitude, flat_sin * magnitude

        # A normalized chord gives a pure phase interpolation. At a degenerate
        # antipodal midpoint, retain the ordinary 1-D phase rather than
        # producing a zero phasor or dividing by zero.
        safe = magnitude > 1e-6
        normalized_cos = raw_cos / magnitude.clamp_min(1e-6)
        normalized_sin = raw_sin / magnitude.clamp_min(1e-6)
        return (
            torch.where(safe, normalized_cos, flat_cos),
            torch.where(safe, normalized_sin, flat_sin),
        )

    def _fixed_grid_rope_cache(
        self,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Join runtime prefix RoPE to the precomputed fixed grid cache."""

        return (
            torch.cat(
                (
                    cos[: self.prefix_tokens],
                    self._fixed_grid_rope_cos_cached,
                ),
                dim=0,
            ),
            torch.cat(
                (
                    sin[: self.prefix_tokens],
                    self._fixed_grid_rope_sin_cached,
                ),
                dim=0,
            ),
        )

    def _apply_fixed_grid_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if query.shape[1] != expected_tokens:
            raise ValueError(
                f"grid RoPE expected {expected_tokens} tokens, "
                f"got {query.shape[1]}"
            )
        if cos.shape[0] != expected_tokens or sin.shape[0] != expected_tokens:
            raise ValueError(
                "grid RoPE cache length does not match the runtime sequence"
            )
        effective_cos, effective_sin = self._fixed_grid_rope_cache(
            cos,
            sin,
        )
        return apply_rotary_pos_emb(
            query,
            key,
            effective_cos,
            effective_sin,
        )

    def _grid_key_gate(self) -> torch.Tensor:
        assert self.grid_rope_gate is not None
        if self.num_heads == self.num_key_value_heads:
            return self.grid_rope_gate
        heads_per_key = self.num_heads // self.num_key_value_heads
        return self.grid_rope_gate.reshape(
            self.num_key_value_heads,
            heads_per_key,
        ).mean(dim=-1)

    def _apply_grid_rope_residual(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if query.shape[1] != expected_tokens:
            raise ValueError(
                f"grid RoPE expected {expected_tokens} tokens, "
                f"got {query.shape[1]}"
            )
        if cos.shape[0] != expected_tokens or sin.shape[0] != expected_tokens:
            raise ValueError(
                "grid RoPE cache length does not match the runtime sequence"
            )

        # Rotation is linear in cos/sin, so interpolate the tiny positional
        # caches per head and rotate Q/K only once. Materializing both full
        # 1-D and 2-D Q/K tensors was exact but memory-bandwidth bound on GH200.
        grid_cos = torch.cat(
            (
                cos[: self.prefix_tokens],
                self._grid_rope_cos_cached,
            ),
            dim=0,
        )
        grid_sin = torch.cat(
            (
                sin[: self.prefix_tokens],
                self._grid_rope_sin_cached,
            ),
            dim=0,
        )
        cos_delta = grid_cos - cos
        sin_delta = grid_sin - sin
        query_gate = self.grid_rope_gate.to(cos.dtype).view(
            1,
            self.num_heads,
            1,
        )
        key_gate = self._grid_key_gate().to(cos.dtype).view(
            1,
            self.num_key_value_heads,
            1,
        )
        query_cos = cos.unsqueeze(1) + query_gate * cos_delta.unsqueeze(1)
        query_sin = sin.unsqueeze(1) + query_gate * sin_delta.unsqueeze(1)
        key_cos = cos.unsqueeze(1) + key_gate * cos_delta.unsqueeze(1)
        key_sin = sin.unsqueeze(1) + key_gate * sin_delta.unsqueeze(1)

        query_dtype = query.dtype
        key_dtype = key.dtype
        query = query.to(cos.dtype)
        key = key.to(cos.dtype)
        query = (
            query * query_cos.unsqueeze(0)
            + rotate_half(query) * query_sin.unsqueeze(0)
        )
        key = (
            key * key_cos.unsqueeze(0)
            + rotate_half(key) * key_sin.unsqueeze(0)
        )
        return query.to(query_dtype), key.to(key_dtype)

    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # hidden_states: [bs, seq_len, num_heads, head_dim]
        qkv = self.qkv_proj(hidden_states)

        # Split head
        qkv = qkv.view(batch_size, seq_len, self.num_heads + 2 * self.num_key_value_heads, self.head_dim)
        query = qkv[:, :, :self.num_heads]
        key = qkv[:, :, self.num_heads: self.num_heads + self.num_key_value_heads]
        value = qkv[:, :, self.num_heads + self.num_key_value_heads:]

        # RoPE
        if cos_sin is not None:
            cos, sin = cos_sin
            if self.grid_rope_fixed_mix is not None:
                query, key = self._apply_fixed_grid_rope(
                    query,
                    key,
                    cos,
                    sin,
                )
            elif self.grid_rope_residual:
                query, key = self._apply_grid_rope_residual(
                    query,
                    key,
                    cos,
                    sin,
                )
            else:
                query, key = apply_rotary_pos_emb(query, key, cos, sin)

        # flash attn
        query, key, value = map(lambda t: einops.rearrange(t, 'B S H D -> B H S D'), (query, key, value)) # needed for scaled_dot_product_attention but not flash_attn_func
        if self._attention_diagnostic_observer is not None:
            self._attention_diagnostic_observer(
                query.detach(), key.detach(), int(self.prefix_tokens)
            )
        attn_output = scaled_dot_product_attention(query=query, key=key, value=value, is_causal=self.causal)
        attn_output = einops.rearrange(attn_output, 'B H S D -> B S H D')
        # SDPA may return a non-contiguous B,S,H,D tensor on T4/L4-class
        # backends. reshape is identical to view for contiguous outputs and
        # safely handles that backend layout when it is not contiguous.
        attn_output = attn_output.reshape(batch_size, seq_len, self.output_size)  # type: ignore
        return self.o_proj(attn_output)

class LinearSwish(nn.Module):
    def __init__(self, hidden_size: int, reverse=False):
        super().__init__()

        self.linear = CastedLinear(hidden_size, hidden_size, bias=False)
        self.reverse = reverse

    def forward(self, x):
        if self.reverse:
            return F.silu(self.linear(x))
        else:
            return self.linear(F.silu(x))


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, expansion: float):
        super().__init__()
        inter = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)

        self.gate_up_proj = CastedLinear(hidden_size, inter * 2, bias=False)
        self.down_proj    = CastedLinear(inter, hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class SpatialConvSwiGLU(nn.Module):
    """SwiGLU with local 2-D mixing on grid tokens.

    Task-prefix tokens retain the ordinary pointwise SwiGLU path. The expanded
    ``up`` features for the square grid suffix pass through a depthwise
    convolution before gating. Initializing the convolution as a spatial delta
    makes this module exactly equivalent to :class:`SwiGLU` at step zero while
    allowing recurrent training to learn local interactions.
    """

    def __init__(
        self,
        hidden_size: int,
        expansion: float,
        *,
        grid_tokens: int,
        prefix_tokens: int,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("spatial SwiGLU kernel_size must be a positive odd integer")
        grid_side = int(grid_tokens**0.5)
        if grid_side * grid_side != grid_tokens:
            raise ValueError(f"grid_tokens must be square, got {grid_tokens}")

        inter = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)
        self.grid_tokens = grid_tokens
        self.grid_side = grid_side
        self.prefix_tokens = prefix_tokens
        self.kernel_size = kernel_size
        self.gate_up_proj = CastedLinear(hidden_size, inter * 2, bias=False)
        self.down_proj = CastedLinear(inter, hidden_size, bias=False)
        self.depthwise_weight = nn.Parameter(
            torch.zeros(inter, 1, kernel_size, kernel_size)
        )
        with torch.no_grad():
            self.depthwise_weight[:, 0, kernel_size // 2, kernel_size // 2] = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected_tokens = self.prefix_tokens + self.grid_tokens
        if x.shape[-2] != expected_tokens:
            raise ValueError(
                f"spatial SwiGLU expected {expected_tokens} tokens, got {x.shape[-2]}"
            )
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        prefix_up = up[:, : self.prefix_tokens]
        grid_up = up[:, self.prefix_tokens :]
        grid_up = grid_up.reshape(
            up.shape[0], self.grid_side, self.grid_side, up.shape[-1]
        ).permute(0, 3, 1, 2)
        grid_up = F.conv2d(
            grid_up,
            self.depthwise_weight.to(grid_up.dtype),
            padding=self.kernel_size // 2,
            groups=grid_up.shape[1],
        )
        grid_up = grid_up.permute(0, 2, 3, 1).reshape(
            up.shape[0], self.grid_tokens, up.shape[-1]
        )
        mixed_up = torch.cat((prefix_up, grid_up), dim=1)
        return self.down_proj(F.silu(gate) * mixed_up)


def rms_norm(hidden_states: torch.Tensor, variance_epsilon: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)

    variance = hidden_states.square().mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
    return hidden_states.to(input_dtype)
