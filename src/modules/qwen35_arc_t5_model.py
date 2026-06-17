from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.modeling_outputs import Seq2SeqLMOutput
from transformers.models.qwen3_5 import modeling_qwen3_5


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


class Qwen35ArcCrossAttention(nn.Module):
    """Qwen3.5-style gated cross-attention from decoder states into encoder states."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim * 2,
            bias=getattr(config, "attention_bias", False),
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=getattr(config, "attention_bias", False),
        )
        self.q_norm = modeling_qwen3_5.Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = modeling_qwen3_5.Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        nn.init.zeros_(self.o_proj.weight)
        if self.o_proj.bias is not None:
            nn.init.zeros_(self.o_proj.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, target_len, _ = hidden_states.shape
        source_len = encoder_hidden_states.shape[1]

        query_and_gate = self.q_proj(hidden_states).view(
            batch_size, target_len, self.num_heads, self.head_dim * 2
        )
        query_states, gate = torch.chunk(query_and_gate, 2, dim=-1)
        gate = gate.reshape(batch_size, target_len, self.num_heads * self.head_dim)

        key_states = self.k_proj(encoder_hidden_states).view(
            batch_size, source_len, self.num_key_value_heads, self.head_dim
        )
        value_states = self.v_proj(encoder_hidden_states).view(
            batch_size, source_len, self.num_key_value_heads, self.head_dim
        )

        query_states = self.q_norm(query_states).transpose(1, 2)
        key_states = self.k_norm(key_states).transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        key_states = _repeat_kv(key_states, self.num_key_value_groups)
        value_states = _repeat_kv(value_states, self.num_key_value_groups)

        attn_mask = None
        if encoder_attention_mask is not None:
            attn_mask = (1 - encoder_attention_mask[:, None, None, :]).to(query_states.dtype)
            attn_mask = attn_mask * torch.finfo(query_states.dtype).min

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scaling,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, target_len, self.num_heads * self.head_dim)
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


@dataclass
class Qwen35ArcT5Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    decoder_input_ids: torch.Tensor
    labels: torch.Tensor | None = None


class Qwen35ArcT5ForConditionalGeneration(nn.Module):
    """Experimental Qwen3.5 ARC encoder-decoder bridge.

    The intended first configuration is asymmetric:
    - encoder: Qwen3.5 9B text checkpoint with reduced ARC-16 tokenizer
    - decoder: Qwen3.5 2B text checkpoint with reduced ARC-16 tokenizer
    - encoder full-attention layers run bidirectionally via ``config.is_causal=False``
    - encoder linear-attention / DeltaNet layers are left directional
    - decoder remains causal and receives newly initialized gated cross-attention
    """

    def __init__(
        self,
        encoder_model_path: str,
        decoder_model_path: str,
        cross_attention_layers: str = "upper_half",
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str | None = "sdpa",
        gradient_checkpointing: bool = False,
        quantize_backbones_4bit: bool = False,
        output_logit_adapter: bool = False,
    ):
        super().__init__()
        model_kwargs = {
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        if quantize_backbones_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            if torch.cuda.is_available():
                model_kwargs["device_map"] = {"": torch.cuda.current_device()}

        encoder_lm = AutoModelForCausalLM.from_pretrained(encoder_model_path, **model_kwargs)
        decoder_lm = AutoModelForCausalLM.from_pretrained(decoder_model_path, **model_kwargs)

        self.encoder = encoder_lm.model
        self.decoder = decoder_lm.model
        self.lm_head = decoder_lm.lm_head
        self.config = decoder_lm.config
        self.encoder_config = encoder_lm.config
        self.decoder_config = decoder_lm.config
        self.gradient_checkpointing = gradient_checkpointing
        self.quantize_backbones_4bit = quantize_backbones_4bit
        self.output_logit_adapter_enabled = output_logit_adapter

        # Qwen3.5 create_causal_mask explicitly supports this flag. This affects
        # full-attention layers; DeltaNet/linear-attention layers stay directional.
        self.encoder.config.is_causal = False
        self.decoder.config.is_causal = True

        self.cross_attention_layer_ids = self._parse_cross_attention_layers(
            cross_attention_layers, self.decoder_config.num_hidden_layers
        )
        self.cross_attention_layers = nn.ModuleDict()
        self.cross_attention_norms = nn.ModuleDict()
        for layer_idx in self.cross_attention_layer_ids:
            key = str(layer_idx)
            self.cross_attention_norms[key] = modeling_qwen3_5.Qwen3_5RMSNorm(
                self.decoder_config.hidden_size, eps=self.decoder_config.rms_norm_eps
            )
            self.cross_attention_layers[key] = Qwen35ArcCrossAttention(self.decoder_config)

        if self.encoder_config.hidden_size == self.decoder_config.hidden_size:
            self.encoder_to_decoder = nn.Identity()
        else:
            self.encoder_to_decoder = nn.Linear(
                self.encoder_config.hidden_size,
                self.decoder_config.hidden_size,
                bias=False,
            )
        self.output_logit_adapter = None
        if output_logit_adapter:
            self.output_logit_adapter = nn.Linear(
                self.decoder_config.hidden_size,
                self.decoder_config.vocab_size,
                bias=True,
            )
            nn.init.zeros_(self.output_logit_adapter.weight)
            nn.init.zeros_(self.output_logit_adapter.bias)
        if self.quantize_backbones_4bit:
            self.move_trainable_modules_to(
                device=next(self.decoder.parameters()).device,
                dtype=torch_dtype,
            )

    def move_trainable_modules_to(self, device: torch.device, dtype: torch.dtype) -> None:
        self.cross_attention_layers.to(device=device, dtype=dtype)
        self.cross_attention_norms.to(device=device, dtype=dtype)
        self.encoder_to_decoder.to(device=device, dtype=dtype)
        if self.output_logit_adapter is not None:
            self.output_logit_adapter.to(device=device, dtype=dtype)
        if any(param.requires_grad for param in self.encoder.embed_tokens.parameters()):
            self.encoder.embed_tokens.to(device=device, dtype=dtype)
        if any(param.requires_grad for param in self.decoder.embed_tokens.parameters()):
            self.decoder.embed_tokens.to(device=device, dtype=dtype)
        if any(param.requires_grad for param in self.lm_head.parameters()):
            self.lm_head.to(device=device, dtype=dtype)

    @staticmethod
    def _parse_cross_attention_layers(spec: str, num_layers: int) -> list[int]:
        spec = spec.strip().lower()
        if spec in {"all", "every"}:
            return list(range(num_layers))
        if spec in {"upper_half", "top_half", "upper-half", "top-half"}:
            return list(range(num_layers // 2, num_layers))
        if spec in {"none", ""}:
            return []
        values = []
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            value = int(item)
            if value < 0:
                value += num_layers
            if value < 0 or value >= num_layers:
                raise ValueError(f"Cross-attention layer index out of range: {item}")
            values.append(value)
        return sorted(set(values))

    def freeze_backbones_for_warmup(
        self,
        *,
        train_encoder_embeddings: bool = False,
        train_decoder_embeddings: bool = False,
        train_lm_head: bool = False,
    ) -> None:
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False
        for param in self.lm_head.parameters():
            param.requires_grad = train_lm_head
        if train_encoder_embeddings:
            for param in self.encoder.embed_tokens.parameters():
                param.requires_grad = True
        if train_decoder_embeddings:
            for param in self.decoder.embed_tokens.parameters():
                param.requires_grad = True
        for param in self.cross_attention_layers.parameters():
            param.requires_grad = True
        for param in self.cross_attention_norms.parameters():
            param.requires_grad = True
        for param in self.encoder_to_decoder.parameters():
            param.requires_grad = True
        if self.output_logit_adapter is not None:
            for param in self.output_logit_adapter.parameters():
                param.requires_grad = True

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    @staticmethod
    def _has_trainable_params(module: nn.Module) -> bool:
        return any(param.requires_grad for param in module.parameters())

    def trainable_state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    def load_trainable_state_dict_cpu(self, state: dict[str, torch.Tensor]) -> None:
        params = dict(self.named_parameters())
        for name, tensor in state.items():
            params[name].data.copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if self.training and not self._has_trainable_params(self.encoder):
            with torch.no_grad():
                encoder_outputs = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
            encoder_hidden_states = encoder_outputs.last_hidden_state.detach()
        else:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state
        return self.encoder_to_decoder(encoder_hidden_states)

    def _qwen35_position_ids(self, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(seq_len, device=device, dtype=torch.long)
        position_ids = positions.view(1, 1, -1).expand(4, batch_size, -1)
        return position_ids[0], position_ids[1:]

    def _make_decoder_masks(
        self,
        inputs_embeds: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        text_position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        decoder_attention_mask = torch.ones_like(decoder_input_ids)
        causal_mask = modeling_qwen3_5.create_causal_mask(
            config=self.decoder.config,
            inputs_embeds=inputs_embeds,
            attention_mask=decoder_attention_mask,
            past_key_values=None,
            position_ids=text_position_ids,
        )
        linear_attn_mask = self.decoder._update_linear_attn_mask(decoder_attention_mask, None)
        return causal_mask, linear_attn_mask

    def _decode_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        causal_mask: torch.Tensor | None,
        linear_attn_mask: torch.Tensor | None,
        text_position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        decoder_layer = self.decoder.layers[layer_idx]
        layer_type = getattr(decoder_layer, "layer_type", self.decoder.config.layer_types[layer_idx])
        layer_mask = linear_attn_mask if layer_type == "linear_attention" else causal_mask
        hidden_states = decoder_layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=layer_mask,
            position_ids=text_position_ids,
            past_key_values=None,
            use_cache=False,
        )
        key = str(layer_idx)
        if key in self.cross_attention_layers:
            residual = hidden_states
            hidden_states = self.cross_attention_norms[key](hidden_states)
            hidden_states = residual + self.cross_attention_layers[key](
                hidden_states, encoder_hidden_states, encoder_attention_mask
            )
        return hidden_states

    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        inputs_embeds = self.decoder.embed_tokens(decoder_input_ids)
        batch_size, seq_len = decoder_input_ids.shape
        text_position_ids, rope_position_ids = self._qwen35_position_ids(
            batch_size, seq_len, decoder_input_ids.device
        )
        causal_mask, linear_attn_mask = self._make_decoder_masks(
            inputs_embeds, decoder_input_ids, text_position_ids
        )
        hidden_states = inputs_embeds
        position_embeddings = self.decoder.rotary_emb(hidden_states, rope_position_ids)

        for layer_idx in range(self.decoder.config.num_hidden_layers):
            decoder_layer = self.decoder.layers[layer_idx]
            has_cross_attention = str(layer_idx) in self.cross_attention_layers
            needs_graph = (
                hidden_states.requires_grad
                or self._has_trainable_params(decoder_layer)
                or (has_cross_attention and encoder_hidden_states.requires_grad)
                or (
                    has_cross_attention
                    and self._has_trainable_params(self.cross_attention_layers[str(layer_idx)])
                )
            )

            if self.training and not needs_graph:
                with torch.no_grad():
                    hidden_states = self._decode_layer(
                        layer_idx,
                        hidden_states,
                        encoder_hidden_states,
                        encoder_attention_mask,
                        causal_mask,
                        linear_attn_mask,
                        text_position_ids,
                        position_embeddings,
                    ).detach()
            elif self.training and self.gradient_checkpointing:
                cos, sin = position_embeddings

                def layer_forward(
                    layer_hidden: torch.Tensor,
                    layer_encoder_hidden: torch.Tensor,
                    layer_cos: torch.Tensor,
                    layer_sin: torch.Tensor,
                ) -> torch.Tensor:
                    return self._decode_layer(
                        layer_idx,
                        layer_hidden,
                        layer_encoder_hidden,
                        encoder_attention_mask,
                        causal_mask,
                        linear_attn_mask,
                        text_position_ids,
                        (layer_cos, layer_sin),
                    )

                hidden_states = checkpoint(
                    layer_forward,
                    hidden_states,
                    encoder_hidden_states,
                    cos,
                    sin,
                    use_reentrant=False,
                )
            else:
                hidden_states = self._decode_layer(
                    layer_idx,
                    hidden_states,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    causal_mask,
                    linear_attn_mask,
                    text_position_ids,
                    position_embeddings,
                )
        hidden_states = self.decoder.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        if self.output_logit_adapter is not None:
            logits = logits + self.output_logit_adapter(hidden_states)
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> Seq2SeqLMOutput:
        encoder_hidden_states = self.encode(input_ids, attention_mask)
        logits = self.decode(decoder_input_ids, encoder_hidden_states, attention_mask)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return Seq2SeqLMOutput(loss=loss, logits=logits)

    @torch.no_grad()
    def generate_arc(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_start_token_id: int,
        eos_token_id: int,
        max_new_tokens: int,
        allowed_token_ids: Iterable[int],
    ) -> list[int]:
        self.eval()
        allowed = torch.tensor(list(allowed_token_ids), device=input_ids.device, dtype=torch.long)
        encoder_hidden_states = self.encode(input_ids, attention_mask)
        generated = torch.tensor(
            [[decoder_start_token_id]], device=input_ids.device, dtype=torch.long
        )
        for _ in range(max_new_tokens):
            logits = self.decode(generated, encoder_hidden_states, attention_mask)[:, -1, :]
            masked = torch.full_like(logits, torch.finfo(logits.dtype).min)
            masked[:, allowed] = logits[:, allowed]
            next_token = masked.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            if int(next_token.item()) == eos_token_id:
                break
        return generated[0, 1:].detach().cpu().tolist()
