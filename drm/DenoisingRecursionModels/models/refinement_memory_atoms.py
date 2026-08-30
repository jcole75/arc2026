"""Compact task memory backed by reusable low-rank residual atoms.

The module separates a slowly learned atom dictionary from a tiny per-example
code.  The code is initialized from the support encoder, optionally updated at
DRM macrocycle boundaries, and read only into scratchpad THINK injections.

The scalar read gate is initialized to zero.  Attaching the module to an
existing dense checkpoint is therefore function preserving even though the
initializer, atoms, and updater have ordinary trainable initializations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import nn

from models.common import trunc_normal_init_
from models.layers import CastedLinear, rms_norm


@dataclass(frozen=True)
class RefinementMemoryUpdateContext:
    """Clock and task context for one macrocycle consolidation."""

    task_vector: torch.Tensor
    outer_timestep: torch.Tensor
    mask_fraction: torch.Tensor
    macrocycle: int
    total_macrocycles: int
    support_inputs: torch.Tensor | None = None
    support_labels: torch.Tensor | None = None
    support_mask: torch.Tensor | None = None


class RefinementMemoryAtoms(nn.Module):
    """Sparse functional atoms addressed by a recurrent task code."""

    UPDATE_MODES = {
        "static",
        "recurrent",
        "grounded",
        "carrier_grounded",
    }

    def __init__(
        self,
        *,
        hidden_size: int,
        prefix_tokens: int,
        num_atoms: int = 32,
        atom_rank: int = 8,
        active_atoms: int = 4,
        update_mode: str = "recurrent",
        update_rank: int = 128,
        temperature: float = 1.0,
        update_scale: float = 0.1,
        grid_tokens: int = 0,
        vocab_size: int = 0,
        support_probe: bool = False,
        support_probe_width: int = 64,
        support_probe_layers: int = 2,
        support_probe_heads: int = 4,
        grounded_step_scale: float = 0.05,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if prefix_tokens < 0:
            raise ValueError("prefix_tokens must be nonnegative")
        if num_atoms <= 0 or atom_rank <= 0 or update_rank <= 0:
            raise ValueError("atom counts and ranks must be positive")
        if not 0 < active_atoms <= num_atoms:
            raise ValueError("active_atoms must be in [1, num_atoms]")
        if update_mode not in self.UPDATE_MODES:
            raise ValueError(
                "update_mode must be 'static', 'recurrent', 'grounded', or "
                "'carrier_grounded'"
            )
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(update_scale) or update_scale <= 0:
            raise ValueError("update_scale must be finite and positive")
        if not math.isfinite(grounded_step_scale) or grounded_step_scale <= 0:
            raise ValueError(
                "grounded_step_scale must be finite and positive"
            )
        if support_probe:
            if grid_tokens <= 0 or math.isqrt(grid_tokens) ** 2 != grid_tokens:
                raise ValueError(
                    "support probe requires a positive square grid token count"
                )
            if vocab_size <= 0:
                raise ValueError("support probe requires a positive vocab size")
            if support_probe_width <= 0 or support_probe_layers <= 0:
                raise ValueError(
                    "support probe width and layers must be positive"
                )
            if (
                support_probe_heads <= 0
                or support_probe_width % support_probe_heads != 0
            ):
                raise ValueError(
                    "support probe width must be divisible by its head count"
                )
        if update_mode == "grounded" and not support_probe:
            raise ValueError("grounded updates require the support probe")

        self.hidden_size = hidden_size
        self.prefix_tokens = prefix_tokens
        self.num_atoms = num_atoms
        self.atom_rank = atom_rank
        self.active_atoms = active_atoms
        self.update_mode = update_mode
        self.update_rank = update_rank
        self.temperature = temperature
        self.update_scale = update_scale
        self.grid_tokens = grid_tokens
        self.vocab_size = vocab_size
        self.support_probe_enabled = support_probe
        self.grounded_step_scale = grounded_step_scale
        self.norm_eps = norm_eps

        self.code_initializer = CastedLinear(
            hidden_size,
            num_atoms,
            bias=True,
        )
        self.atom_down = nn.Parameter(
            trunc_normal_init_(
                torch.empty(num_atoms, hidden_size, atom_rank),
                std=hidden_size**-0.5,
            )
        )
        self.atom_up = nn.Parameter(
            trunc_normal_init_(
                torch.empty(num_atoms, atom_rank, hidden_size),
                std=atom_rank**-0.5,
            )
        )
        self.read_gate = nn.Parameter(torch.zeros(()))

        # delta-Z, delta-Y, evolving prefix, support vector, current code, and
        # four normalized clock scalars form the consolidation observation.
        update_inputs = 4 * hidden_size + num_atoms + 4
        self.update_down = CastedLinear(update_inputs, update_rank, bias=True)
        self.update_delta = CastedLinear(update_rank, num_atoms, bias=True)
        self.update_gate = CastedLinear(update_rank, num_atoms, bias=True)
        # A code-only decoder supplies the carrier-forcing objective.  Its
        # target is the normalized support/query-input task vector; query
        # labels never enter this path.  The bottleneck is exactly the atom
        # code, so successful reconstruction is evidence that c0 can carry the
        # task representation rather than merely address atoms opportunistically.
        self.carrier_decoder_down = CastedLinear(
            num_atoms,
            update_rank,
            bias=True,
        )
        self.carrier_decoder_up = CastedLinear(
            update_rank,
            hidden_size,
            bias=True,
        )
        if support_probe:
            self.support_probe_token_embedding = nn.Embedding(
                vocab_size,
                support_probe_width,
                padding_idx=0,
            )
            self.support_probe_position = nn.Parameter(
                trunc_normal_init_(
                    torch.empty(grid_tokens, support_probe_width),
                    std=support_probe_width**-0.5,
                )
            )
            self.support_probe_code = CastedLinear(
                num_atoms,
                support_probe_width,
                bias=True,
            )
            probe_layer = nn.TransformerEncoderLayer(
                d_model=support_probe_width,
                nhead=support_probe_heads,
                dim_feedforward=2 * support_probe_width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.support_probe_transformer = nn.TransformerEncoder(
                probe_layer,
                num_layers=support_probe_layers,
                enable_nested_tensor=False,
            )
            self.support_probe_head = nn.Linear(
                support_probe_width,
                vocab_size,
            )
        with torch.no_grad():
            # A modest retention bias keeps early updates conservative without
            # making the updater dead.  Exact dense equivalence comes from the
            # separate zero read gate.
            self.update_gate.bias.fill_(-2.0)  # type: ignore[union-attr]

    def initialize_code(self, task_vector: torch.Tensor) -> torch.Tensor:
        """Compile the support-derived task vector into atom logits."""

        if task_vector.ndim != 2 or task_vector.shape[-1] != self.hidden_size:
            raise ValueError(
                "task_vector must have shape [batch, hidden_size]"
            )
        return self.code_initializer(
            rms_norm(task_vector, self.norm_eps)
        )

    def _selection(
        self,
        code: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if code.ndim != 2 or code.shape[-1] != self.num_atoms:
            raise ValueError("memory code must have shape [batch, num_atoms]")
        top_values, top_indices = torch.topk(
            code,
            k=self.active_atoms,
            dim=-1,
        )
        weights = torch.softmax(
            top_values.to(torch.float32) / self.temperature,
            dim=-1,
        ).to(code.dtype)
        return top_indices, weights

    def reconstruct_task(
        self,
        code: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Decode a task representation through only the compact atom code."""

        if code.ndim != 2 or code.shape[-1] != self.num_atoms:
            raise ValueError("memory code must have shape [batch, num_atoms]")
        if task_vector.shape != (code.shape[0], self.hidden_size):
            raise ValueError(
                "task_vector must have shape [batch, hidden_size]"
            )
        target = rms_norm(
            task_vector.to(code.dtype),
            self.norm_eps,
        ).detach()
        prediction = self.carrier_decoder_up(
            F.silu(self.carrier_decoder_down(code))
        )
        per_example_loss = (
            prediction.to(torch.float32)
            - target.to(torch.float32)
        ).square().mean(dim=-1)
        cosine = F.cosine_similarity(
            prediction.to(torch.float32),
            target.to(torch.float32),
            dim=-1,
            eps=self.norm_eps,
        )
        diagnostics = {
            "loss": per_example_loss.detach().mean(),
            "cosine": cosine.detach().mean(),
            "prediction_rms": (
                prediction.detach().to(torch.float32).square().mean().sqrt()
            ),
        }
        return per_example_loss, diagnostics

    def support_probe_loss(
        self,
        code: torch.Tensor,
        *,
        support_inputs: torch.Tensor,
        support_labels: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Predict demonstration outputs using inputs plus the compact code."""

        if not self.support_probe_enabled:
            raise RuntimeError("support probe is not enabled")
        if support_inputs.shape != support_labels.shape:
            raise ValueError("support inputs and labels must have equal shapes")
        if support_inputs.ndim != 3:
            raise ValueError(
                "support inputs must have shape [batch, supports, tokens]"
            )
        batch_size, support_count, token_count = support_inputs.shape
        if token_count != self.grid_tokens:
            raise ValueError("support probe received the wrong token count")
        if support_mask.shape != (batch_size, support_count):
            raise ValueError(
                "support mask must have shape [batch, supports]"
            )
        if code.shape != (batch_size, self.num_atoms):
            raise ValueError("support probe received the wrong code shape")

        flat_inputs = support_inputs.reshape(-1, token_count).to(torch.long)
        features = self.support_probe_token_embedding(flat_inputs)
        features = features + self.support_probe_position.to(features.dtype)[
            None
        ]
        code_context = self.support_probe_code(code).repeat_interleave(
            support_count,
            dim=0,
        )
        features = features + code_context[:, None].to(features.dtype)
        features = self.support_probe_transformer(features)
        logits = self.support_probe_head(features).to(torch.float32)

        labels = support_labels.reshape(-1, token_count).to(torch.long)
        valid_tokens = (
            support_mask.to(torch.bool).reshape(-1, 1)
            & labels.gt(0)
            & labels.lt(self.vocab_size)
        )
        safe_labels = labels.clamp(min=0, max=self.vocab_size - 1)
        token_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            safe_labels.reshape(-1),
            reduction="none",
        ).view(batch_size, support_count, token_count)
        valid = valid_tokens.view(batch_size, support_count, token_count)
        counts = valid.sum(dim=(1, 2)).clamp_min(1)
        per_example_loss = (
            (token_loss * valid.to(token_loss.dtype)).sum(dim=(1, 2))
            / counts
        )
        predictions = logits.argmax(dim=-1).view(
            batch_size,
            support_count,
            token_count,
        )
        correct = (
            predictions.eq(safe_labels.view_as(predictions)) & valid
        ).sum(dim=(1, 2))
        accuracy = correct.to(torch.float32) / counts
        return per_example_loss, {
            "loss": per_example_loss.detach().mean(),
            "accuracy": accuracy.detach().mean(),
            "valid_tokens": counts.detach().to(torch.float32).mean(),
        }

    def _grounded_consolidate(
        self,
        code: torch.Tensor,
        context: RefinementMemoryUpdateContext,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Take one accepted support-energy gradient step in code space."""

        if (
            context.support_inputs is None
            or context.support_labels is None
            or context.support_mask is None
        ):
            raise ValueError(
                "grounded memory updates require support inputs, labels, and mask"
            )
        outer_grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.enable_grad():
            probe_code = code.detach().clone().requires_grad_(True)
            before, _ = self.support_probe_loss(
                probe_code,
                support_inputs=context.support_inputs,
                support_labels=context.support_labels,
                support_mask=context.support_mask,
            )
            gradient = torch.autograd.grad(
                before.sum(),
                probe_code,
                create_graph=False,
                retain_graph=False,
            )[0]
            gradient_rms = gradient.to(torch.float32).square().mean(
                dim=-1,
                keepdim=True,
            ).sqrt()
            direction = gradient / gradient_rms.to(gradient.dtype).clamp_min(
                1e-6
            )
            candidate = (
                probe_code.detach()
                - self.grounded_step_scale * direction.detach()
            )
            with torch.no_grad():
                after, _ = self.support_probe_loss(
                    candidate,
                    support_inputs=context.support_inputs,
                    support_labels=context.support_labels,
                    support_mask=context.support_mask,
                )
            accepted = after < before.detach()
            selected_after = torch.where(
                accepted,
                after,
                before.detach(),
            )
            selected = torch.where(
                accepted[:, None],
                candidate,
                probe_code.detach(),
            ).to(code.dtype)

        if outer_grad_enabled:
            new_code = code + (selected - code).detach()
        else:
            new_code = selected
        code_delta = new_code - code
        candidate_delta = candidate.to(code.dtype) - code
        return new_code, {
            "update_gate": accepted.detach().to(torch.float32).mean(),
            "code_delta_rms": (
                code_delta.detach().to(torch.float32).square().mean().sqrt()
            ),
            "candidate_delta_rms": (
                candidate_delta.detach().to(torch.float32).square().mean().sqrt()
            ),
            "updated_code_rms": (
                new_code.detach().to(torch.float32).square().mean().sqrt()
            ),
            "grounded_support_loss_before": before.detach().mean(),
            "grounded_support_loss_after": selected_after.detach().mean(),
            "grounded_support_improvement": (
                before.detach() - selected_after.detach()
            ).mean(),
            "grounded_gradient_rms": gradient_rms.detach().mean(),
            "grounded_accepted_fraction": (
                accepted.detach().to(torch.float32).mean()
            ),
        }

    def _carrier_grounded_consolidate(
        self,
        code: torch.Tensor,
        context: RefinementMemoryUpdateContext,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Repair c by descending its support-derived carrier energy."""

        outer_grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.enable_grad():
            probe_code = code.detach().clone().requires_grad_(True)
            before, _ = self.reconstruct_task(
                probe_code,
                context.task_vector,
            )
            gradient = torch.autograd.grad(
                before.sum(),
                probe_code,
                create_graph=False,
                retain_graph=False,
            )[0]
            gradient_rms = gradient.to(torch.float32).square().mean(
                dim=-1,
                keepdim=True,
            ).sqrt()
            direction = gradient / gradient_rms.to(gradient.dtype).clamp_min(
                1e-6
            )
            candidate = (
                probe_code.detach()
                - self.grounded_step_scale * direction.detach()
            )
            with torch.no_grad():
                after, _ = self.reconstruct_task(
                    candidate,
                    context.task_vector,
                )
            accepted = after < before.detach()
            selected_after = torch.where(
                accepted,
                after,
                before.detach(),
            )
            selected = torch.where(
                accepted[:, None],
                candidate,
                probe_code.detach(),
            ).to(code.dtype)

        if outer_grad_enabled:
            new_code = code + (selected - code).detach()
        else:
            new_code = selected
        code_delta = new_code - code
        candidate_delta = candidate.to(code.dtype) - code
        return new_code, {
            "update_gate": accepted.detach().to(torch.float32).mean(),
            "code_delta_rms": (
                code_delta.detach().to(torch.float32).square().mean().sqrt()
            ),
            "candidate_delta_rms": (
                candidate_delta.detach().to(torch.float32).square().mean().sqrt()
            ),
            "updated_code_rms": (
                new_code.detach().to(torch.float32).square().mean().sqrt()
            ),
            "grounded_support_loss_before": before.detach().mean(),
            "grounded_support_loss_after": selected_after.detach().mean(),
            "grounded_support_improvement": (
                before.detach() - selected_after.detach()
            ).mean(),
            "grounded_gradient_rms": gradient_rms.detach().mean(),
            "grounded_accepted_fraction": (
                accepted.detach().to(torch.float32).mean()
            ),
        }

    def read(
        self,
        hidden_states: torch.Tensor,
        code: torch.Tensor,
        *,
        disable: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Decode selected atoms into a THINK-path injection residual."""

        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, tokens, hidden]")
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("hidden_states has the wrong hidden size")
        if code.shape[0] != hidden_states.shape[0]:
            raise ValueError("memory code batch does not match hidden states")
        if self.prefix_tokens >= hidden_states.shape[1]:
            raise ValueError("prefix_tokens must leave at least one grid token")

        indices, weights = self._selection(code)
        cells = rms_norm(
            hidden_states[:, self.prefix_tokens :],
            self.norm_eps,
        )
        down = self.atom_down[indices].to(cells.dtype)
        up = self.atom_up[indices].to(cells.dtype)
        features = F.silu(
            torch.einsum("bth,bkhr->btkr", cells, down)
        )
        atom_outputs = torch.einsum("btkr,bkrh->btkh", features, up)
        mixed = (
            atom_outputs * weights[:, None, :, None]
        ).sum(dim=2)
        gate = torch.tanh(self.read_gate).to(mixed.dtype)
        if disable:
            gate = torch.zeros_like(gate)
        grid_residual = gate * mixed
        if self.prefix_tokens:
            residual = torch.cat(
                (
                    torch.zeros_like(
                        hidden_states[:, : self.prefix_tokens]
                    ),
                    grid_residual,
                ),
                dim=1,
            )
        else:
            residual = grid_residual

        probabilities = weights.to(torch.float32)
        entropy = -(
            probabilities * probabilities.clamp_min(1e-9).log()
        ).sum(dim=-1)
        atom_load = torch.zeros(
            self.num_atoms,
            device=code.device,
            dtype=torch.float32,
        )
        atom_load.scatter_add_(
            0,
            indices.reshape(-1),
            probabilities.reshape(-1),
        )
        atom_load = atom_load / max(code.shape[0], 1)
        diagnostics = {
            "code_rms": code.detach().to(torch.float32).square().mean().sqrt(),
            "read_gate": gate.detach().to(torch.float32),
            "read_gate_abs": gate.detach().to(torch.float32).abs(),
            "residual_rms": residual.detach().to(torch.float32).square().mean().sqrt(),
            "atom_entropy": entropy.detach().mean(),
            "effective_atoms": entropy.detach().exp().mean(),
            "top_weight": probabilities.detach().max(dim=-1).values.mean(),
            "atom_load": atom_load.detach(),
        }
        return residual, diagnostics

    def consolidate(
        self,
        code: torch.Tensor,
        *,
        scratch_before: torch.Tensor,
        scratch_after: torch.Tensor,
        decode_before: torch.Tensor,
        decode_after: torch.Tensor,
        context: RefinementMemoryUpdateContext,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Update the fixed-size code from one completed macrocycle."""

        if self.update_mode != "recurrent":
            if self.update_mode == "grounded":
                return self._grounded_consolidate(code, context)
            if self.update_mode == "carrier_grounded":
                return self._carrier_grounded_consolidate(code, context)
            zero = code.new_zeros((), dtype=torch.float32)
            return code, {
                "update_gate": zero,
                "code_delta_rms": zero,
                "candidate_delta_rms": zero,
                "updated_code_rms": code.detach().to(torch.float32).square().mean().sqrt(),
                "grounded_support_loss_before": zero,
                "grounded_support_loss_after": zero,
                "grounded_support_improvement": zero,
                "grounded_gradient_rms": zero,
                "grounded_accepted_fraction": zero,
            }
        states = (
            scratch_before,
            scratch_after,
            decode_before,
            decode_after,
        )
        if any(state.shape != states[0].shape for state in states[1:]):
            raise ValueError("memory consolidation states must have equal shapes")
        if states[0].shape[0] != code.shape[0]:
            raise ValueError("memory consolidation batch does not match code")
        if context.total_macrocycles <= 0:
            raise ValueError("total_macrocycles must be positive")
        if not 0 <= context.macrocycle < context.total_macrocycles:
            raise ValueError("macrocycle is outside the configured range")

        grid_slice = slice(self.prefix_tokens, None)
        delta_scratch = (
            rms_norm(scratch_after[:, grid_slice], self.norm_eps)
            - rms_norm(scratch_before[:, grid_slice], self.norm_eps)
        ).mean(dim=1)
        delta_decode = (
            rms_norm(decode_after[:, grid_slice], self.norm_eps)
            - rms_norm(decode_before[:, grid_slice], self.norm_eps)
        ).mean(dim=1)
        if self.prefix_tokens:
            prefix_summary = rms_norm(
                decode_after[:, : self.prefix_tokens],
                self.norm_eps,
            ).mean(dim=1)
        else:
            prefix_summary = torch.zeros_like(delta_decode)
        task = rms_norm(
            context.task_vector.to(delta_decode.dtype),
            self.norm_eps,
        )
        outer = context.outer_timestep.to(delta_decode.dtype).reshape(-1, 1)
        masked = context.mask_fraction.to(delta_decode.dtype).reshape(-1, 1)
        progress_value = float(context.macrocycle + 1) / context.total_macrocycles
        progress = torch.full_like(outer, progress_value)
        clocks = torch.cat((progress, outer, masked, progress * outer), dim=-1)
        update_input = torch.cat(
            (
                delta_scratch,
                delta_decode,
                prefix_summary,
                task,
                code.to(delta_decode.dtype),
                clocks,
            ),
            dim=-1,
        )
        features = F.silu(self.update_down(update_input))
        candidate_delta = self.update_scale * torch.tanh(
            self.update_delta(features)
        )
        gate = torch.sigmoid(self.update_gate(features))
        new_code = code + gate.to(code.dtype) * candidate_delta.to(code.dtype)
        code_delta = new_code - code
        diagnostics = {
            "update_gate": gate.detach().to(torch.float32).mean(),
            "code_delta_rms": code_delta.detach().to(torch.float32).square().mean().sqrt(),
            "candidate_delta_rms": candidate_delta.detach().to(torch.float32).square().mean().sqrt(),
            "updated_code_rms": new_code.detach().to(torch.float32).square().mean().sqrt(),
            "grounded_support_loss_before": code.new_zeros(
                (), dtype=torch.float32
            ),
            "grounded_support_loss_after": code.new_zeros(
                (), dtype=torch.float32
            ),
            "grounded_support_improvement": code.new_zeros(
                (), dtype=torch.float32
            ),
            "grounded_gradient_rms": code.new_zeros(
                (), dtype=torch.float32
            ),
            "grounded_accepted_fraction": code.new_zeros(
                (), dtype=torch.float32
            ),
        }
        return new_code, diagnostics
