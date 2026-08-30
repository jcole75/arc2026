"""Typed active-token workspace for support-conditioned recurrent controllers.

The workspace keeps a small set of continuous token states across controller
microsteps.  Each token points into the current ARC grid, chooses a discrete
opcode, updates its private payload, and can write a low-rank residual back to
the pointed cells.  The write projection is exactly zero initialized so a
checkpoint converted to use this module is functionally identical before
continuation training.

This first implementation deliberately uses straight-through opcode choices.
The surrounding routed-loop controller already supplies sampled macro route
actions for policy-gradient training.  Active-token opcodes should be promoted
to sampled RL actions only after a forced-opcode oracle establishes that their
extra action space has counterfactual value.
"""

from __future__ import annotations

import math

from models.layers import CastedLinear, rms_norm
import torch
from torch import nn
import torch.nn.functional as F


class ActiveTokenWorkspace(nn.Module):
    """A compact read/operate/write workspace over flattened ARC cells."""

    OPCODES = ("read", "compare", "write", "halt")
    READ_OPCODE = 0
    COMPARE_OPCODE = 1
    WRITE_OPCODE = 2
    HALT_OPCODE = 3

    def __init__(
        self,
        *,
        hidden_size: int,
        grid_tokens: int,
        num_tokens: int,
        rank: int,
        temperature: float = 1.0,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or grid_tokens <= 0:
            raise ValueError("hidden_size and grid_tokens must be positive")
        if num_tokens <= 0 or rank <= 0:
            raise ValueError("num_tokens and rank must be positive")
        if temperature <= 0:
            raise ValueError("active-token temperature must be positive")

        self.hidden_size = hidden_size
        self.grid_tokens = grid_tokens
        self.num_tokens = num_tokens
        self.rank = rank
        self.temperature = temperature
        self.norm_eps = norm_eps
        self.num_opcodes = len(self.OPCODES)

        # Deterministic, non-identical slot seeds avoid consuming the global RNG
        # and break active-token permutation symmetry at initialization.
        slot = torch.arange(num_tokens, dtype=torch.float32).unsqueeze(1)
        channel = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0)
        scale = torch.exp(
            -math.log(10_000.0)
            * (channel.remainder(2 * max(hidden_size // 2, 1)) // 2)
            / max(hidden_size // 2, 1)
        )
        phase = slot * scale
        slot_seed = torch.where(
            channel.remainder(2) == 0,
            torch.sin(phase),
            torch.cos(phase),
        )
        self.token_seeds = nn.Parameter(0.02 * slot_seed)

        self.task_init = CastedLinear(hidden_size, hidden_size, bias=False)
        self.grid_init = CastedLinear(hidden_size, hidden_size, bias=False)

        self.pointer_query = CastedLinear(hidden_size, rank, bias=False)
        self.pointer_key = CastedLinear(hidden_size, rank, bias=False)
        self.pointer_value = CastedLinear(hidden_size, rank, bias=False)
        self.read_up = CastedLinear(rank, hidden_size, bias=False)

        policy_hidden = max(32, rank)
        feature_size = 3 * hidden_size
        self.opcode_policy = nn.Sequential(
            CastedLinear(feature_size, policy_hidden, bias=True),
            nn.GELU(),
            CastedLinear(policy_hidden, self.num_opcodes, bias=True),
        )
        self.read_update = CastedLinear(hidden_size, hidden_size, bias=False)
        self.compare_update = CastedLinear(
            3 * hidden_size,
            hidden_size,
            bias=True,
        )
        self.transform_update = nn.Sequential(
            CastedLinear(feature_size, 2 * rank, bias=True),
            nn.SiLU(),
            CastedLinear(2 * rank, hidden_size, bias=False),
        )

        self.write_down = CastedLinear(hidden_size, rank, bias=False)
        self.write_out = CastedLinear(rank, hidden_size, bias=False)
        with torch.no_grad():
            # Uniform policy plus deterministic tie-breaking exercises every
            # opcode while preserving a neutral differentiable distribution.
            self.opcode_policy[-1].weight.zero_()
            self.opcode_policy[-1].bias.zero_()  # type: ignore[union-attr]
            self.write_out.weight.zero_()

    def initialize(
        self,
        cells: torch.Tensor,
        task_vector: torch.Tensor,
    ) -> torch.Tensor:
        """Compile support and grid summaries into persistent token payloads."""
        self._validate_cells(cells)
        if task_vector.shape != (cells.shape[0], self.hidden_size):
            raise ValueError(
                "active-token task vector must have shape [batch, hidden]"
            )
        grid_summary = rms_norm(cells, self.norm_eps).mean(dim=1)
        compiled = (
            self.task_init(task_vector)
            + self.grid_init(grid_summary)
        ).unsqueeze(1)
        seeds = self.token_seeds.to(cells.dtype).unsqueeze(0)
        return seeds + compiled.to(cells.dtype)

    def _validate_cells(self, cells: torch.Tensor) -> None:
        expected = (self.grid_tokens, self.hidden_size)
        if cells.ndim != 3 or cells.shape[1:] != expected:
            raise ValueError(
                "active-token cells must have shape "
                f"[batch, {self.grid_tokens}, {self.hidden_size}]"
            )

    def _hard_opcodes(
        self,
        logits: torch.Tensor,
        *,
        microstep: int,
        forced_opcode: int | None,
        forced_write_token: int | None,
        teacher_opcode_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        probabilities = torch.softmax(
            logits / self.temperature,
            dim=-1,
        )
        # At exactly tied initialization, rotate opcodes across token slots and
        # microsteps.  The tiny detached bias affects only the hard decision.
        if teacher_opcode_indices is not None:
            if teacher_opcode_indices.shape != logits.shape[:-1]:
                raise ValueError(
                    "teacher opcode indices must have shape [batch, tokens]"
                )
            if bool(
                (
                    (teacher_opcode_indices < 0)
                    | (teacher_opcode_indices >= self.num_opcodes)
                ).any()
            ):
                raise ValueError("teacher opcode index is out of range")
            if forced_opcode is not None or forced_write_token is not None:
                raise ValueError(
                    "teacher opcodes cannot be combined with forced opcodes"
                )
            selected = teacher_opcode_indices.to(
                device=logits.device,
                dtype=torch.long,
            )
        elif forced_write_token is not None:
            if not 0 <= forced_write_token < self.num_tokens:
                raise ValueError(
                    "forced active-token write token is out of range"
                )
            # Conservative oracle: all tokens default to HALT and exactly one
            # token writes.  This makes the intervention localized and keeps
            # every earlier/later active-token site on the no-write path.
            selected = torch.full(
                logits.shape[:-1],
                self.HALT_OPCODE,
                device=logits.device,
                dtype=torch.long,
            )
            selected[:, forced_write_token] = self.WRITE_OPCODE
        elif forced_opcode is not None:
            if not 0 <= forced_opcode < self.num_opcodes:
                raise ValueError("forced active-token opcode is out of range")
            selected = torch.full(
                logits.shape[:-1],
                forced_opcode,
                device=logits.device,
                dtype=torch.long,
            )
        else:
            slot_indices = torch.arange(
                self.num_tokens,
                device=logits.device,
            )
            preferred = (slot_indices + microstep) % self.num_opcodes
            tie_break = F.one_hot(
                preferred,
                num_classes=self.num_opcodes,
            ).to(logits.dtype) * 1e-6
            selected = (logits + tie_break.unsqueeze(0)).argmax(dim=-1)
        hard = F.one_hot(
            selected,
            num_classes=self.num_opcodes,
        ).to(probabilities.dtype)
        if self.training:
            return hard + probabilities - probabilities.detach()
        return hard

    def step(
        self,
        cells: torch.Tensor,
        tokens: torch.Tensor,
        task_vector: torch.Tensor,
        *,
        microstep: int,
        active: torch.Tensor | None = None,
        forced_opcode: int | None = None,
        forced_write_token: int | None = None,
        teacher_opcode_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one typed read/operate/write microstep.

        Returns updated token payloads, an additive cell residual, and compact
        diagnostics.  ``active`` is an example-level gate used by adaptive
        depth; inactive examples neither update tokens nor write to cells.
        """
        self._validate_cells(cells)
        expected_tokens = (
            cells.shape[0],
            self.num_tokens,
            self.hidden_size,
        )
        if tokens.shape != expected_tokens:
            raise ValueError(
                f"active-token state must have shape {expected_tokens}"
            )
        if task_vector.shape != (cells.shape[0], self.hidden_size):
            raise ValueError(
                "active-token task vector must have shape [batch, hidden]"
            )
        if microstep < 0:
            raise ValueError("active-token microstep must be nonnegative")

        if active is None:
            active_gate = cells.new_ones((cells.shape[0],))
        else:
            if active.shape != (cells.shape[0],):
                raise ValueError("active-token gate must have shape [batch]")
            active_gate = active.to(cells.dtype)

        normalized_tokens = rms_norm(tokens, self.norm_eps)
        normalized_cells = rms_norm(cells, self.norm_eps)
        queries = self.pointer_query(normalized_tokens).to(torch.float32)
        keys = self.pointer_key(normalized_cells).to(torch.float32)
        pointer_logits = torch.einsum("bkr,btr->bkt", queries, keys)
        pointer_logits = pointer_logits / math.sqrt(self.rank)
        pointer_probabilities = torch.softmax(pointer_logits, dim=-1)
        values = self.pointer_value(normalized_cells)
        read_rank = torch.einsum(
            "bkt,btr->bkr",
            pointer_probabilities.to(values.dtype),
            values,
        )
        read = self.read_up(read_rank)

        task = task_vector.to(tokens.dtype).unsqueeze(1).expand_as(tokens)
        policy_features = torch.cat((normalized_tokens, read, task), dim=-1)
        logits = self.opcode_policy(policy_features).to(torch.float32)
        probabilities = torch.softmax(logits / self.temperature, dim=-1)
        choices = self._hard_opcodes(
            logits,
            microstep=microstep,
            forced_opcode=forced_opcode,
            forced_write_token=forced_write_token,
            teacher_opcode_indices=teacher_opcode_indices,
        )
        selected = choices.detach().argmax(dim=-1)

        read_candidate = torch.tanh(self.read_update(read))
        compare_candidate = torch.tanh(
            self.compare_update(
                torch.cat((normalized_tokens - read, read, task), dim=-1)
            )
        )
        transform_candidate = torch.tanh(
            self.transform_update(policy_features)
        )
        halt_candidate = torch.zeros_like(tokens)
        candidates = torch.stack(
            (
                read_candidate,
                compare_candidate,
                transform_candidate,
                halt_candidate,
            ),
            dim=2,
        )
        token_update = (
            choices.to(candidates.dtype).unsqueeze(-1) * candidates
        ).sum(dim=2)
        example_gate = active_gate.view(-1, 1, 1)
        next_tokens = tokens + example_gate * token_update

        write_mask = choices[..., self.WRITE_OPCODE].to(tokens.dtype)
        write_value = self.write_out(F.silu(self.write_down(next_tokens)))
        token_writes = write_mask.unsqueeze(-1) * write_value
        cell_residual = torch.einsum(
            "bkt,bkh->bth",
            pointer_probabilities.to(token_writes.dtype),
            token_writes,
        ) / math.sqrt(self.num_tokens)
        cell_residual = cell_residual * example_gate

        load = torch.bincount(
            selected.reshape(-1),
            weights=(
                active_gate.unsqueeze(1)
                .expand(-1, self.num_tokens)
                .reshape(-1)
                .to(torch.float32)
            ),
            minlength=self.num_opcodes,
        ).to(torch.float32)
        load = load / load.sum().clamp_min(1)
        mean_probability = probabilities.mean(dim=(0, 1))
        balance_loss = self.num_opcodes * torch.square(
            mean_probability - (1.0 / self.num_opcodes)
        ).sum()
        entropy = -(
            probabilities * probabilities.clamp_min(1e-9).log()
        ).sum(dim=-1)
        pointer_entropy = -(
            pointer_probabilities
            * pointer_probabilities.clamp_min(1e-9).log()
        ).sum(dim=-1)
        selected_log_prob = torch.log_softmax(
            logits / self.temperature,
            dim=-1,
        ).gather(-1, selected.unsqueeze(-1)).squeeze(-1)

        diagnostics = {
            "balance_loss": balance_loss,
            "opcode_entropy": entropy.mean().detach(),
            "pointer_entropy": pointer_entropy.mean().detach(),
            "opcode_load": load.detach(),
            "write_rate": (
                (selected == self.WRITE_OPCODE).to(torch.float32).mean().detach()
            ),
            "halt_rate": (
                (selected == self.HALT_OPCODE).to(torch.float32).mean().detach()
            ),
            "oracle_write_rate": tokens.new_tensor(
                0.0 if forced_write_token is None else 1.0 / self.num_tokens,
                dtype=torch.float32,
            ),
            "token_update_rms": token_update.to(torch.float32)
            .square()
            .mean()
            .sqrt()
            .detach(),
            "residual_rms": cell_residual.to(torch.float32)
            .square()
            .mean()
            .sqrt()
            .detach(),
            "opcode_probabilities": probabilities,
            "opcode_logits": logits,
            "pointer_probabilities": pointer_probabilities,
            "opcode_indices": selected,
            # Exposed for later oracle/imitation work.  This is not included in
            # the macro policy-gradient term while choices are straight-through.
            "opcode_log_prob": selected_log_prob,
        }
        return next_tokens, cell_residual, diagnostics
