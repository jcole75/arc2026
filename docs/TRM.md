# Tiny Recursive Model (TRM)

## 1. Background

The **Tiny Recursive Model (TRM)** is a recursive reasoning architecture for ARC puzzle solving.

- **Original Paper:** [arXiv:2510.04871](https://arxiv.org/abs/2510.04871) - Achieves 45% on ARC-AGI-1 and 8% on ARC-AGI-2 using a single 2-layer network (7M parameters) applied recursively.
- **Trelis Research Adaptation:** [trelis.com/arc-agi-2](https://trelis.com/arc-agi-2/) - Extended TRM with test-time training (TTT) for ARC-AGI-2 competition.

The key insight is that recursive application of a tiny network can outperform much larger models on structured reasoning tasks.

## 2. Our Implementation

Our TRM adaptation integrates recursive refinement with encoder-decoder transformers (CodeT5/T5). Rather than using a standalone 2-layer network, we attach a lightweight recursive decoder to a pretrained encoder.

### 2.1 Design Philosophy

Replace standard autoregressive decoding with a **recursive reasoning process** that refines predictions through multiple passes, allowing the model to "think" before committing to an output.

**Key Properties:**
- **Non-autoregressive:** Generates all output positions in parallel per iteration
- **Iterative refinement:** Multiple recursive steps allow correction and improvement
- **Deep supervision:** Loss computed at intermediate steps, not just final output
- **Lightweight:** Small module attached to frozen encoder

### 2.2 Three-State Latent Model

The TRM maintains three distinct representations during refinement:

- **$x$ (Encoder-Conditioned Queries):** Cross-attention output querying encoder hidden states using learned positional embeddings. Computed once per forward pass.
- **$y$ (Answer Representation):** Dynamic target sequence representation, refined through transformer blocks. Projected to vocabulary via `lm_head`.
- **$z$ (Latent Thought/Memory):** Internal reasoning state that accumulates information across refinement iterations.

### 2.3 Architectural Variants

Two TRM decoder variants are implemented in `src/modules/trm.py`:

#### 2.3.1 Attention-Based TrmModule

Uses cross-attention and transformer encoder layers:

```python
class TrmModule(nn.Module):
    # Cross-attention to encoder (computes x)
    self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads)

    # State update blocks (share input projection)
    self.in_proj = nn.Linear(hidden_size * 3, hidden_size)  # [x, y, z] -> h
    self.z_block = nn.TransformerEncoderLayer(...)  # Updates z
    self.y_block = nn.TransformerEncoderLayer(...)  # Updates y

    # Optional halting
    self.halt_head = nn.Linear(hidden_size, 1)
```

**Update Rules:**
1. Compute $x = \text{CrossAttn}(\text{pos\_queries}, \text{encoder\_hidden})$
2. For each supervision step $t$:
   - Inner loop: $z \leftarrow \text{TransformerBlock}(\text{concat}[x, y, z])$ (repeated $n_{latent}$ times)
   - Outer update: $y \leftarrow \text{TransformerBlock}(\text{concat}[x, y, z])$
   - Loss: $\mathcal{L}_t = \text{CE}(\text{lm\_head}(y), \text{labels})$

#### 2.3.2 GRU-Based TrmDecoderModule (Default)

Simpler architecture using GRU cells with direct encoder injection:

```python
class TrmDecoderModule(nn.Module):
    self.encoder_proj = nn.Linear(hidden_size, hidden_size)
    self.pos_emb = nn.Embedding(max_len, hidden_size)
    self.cell = TrmGRUCell(hidden_size)  # GRUCell + LayerNorm + residual
    self.lm_head = nn.Linear(hidden_size, vocab_size)
```

**Update Rule:**
1. $\text{enc\_input} = \text{MeanPool}(\text{encoder\_proj}(\text{encoder\_hidden}))$ (broadcast to target length)
2. Initialize: $z = \text{pos\_emb}(\text{positions})$
3. For each step: $z \leftarrow z + \text{GRUCell}(z, \text{enc\_input})$ (residual connection)
4. Output: $\text{logits} = \text{lm\_head}(\text{LayerNorm}(z))$

## 3. Deep Supervision Training

Both variants use deep supervision to train intermediate representations:

```
Algorithm: TRM Deep Supervision Training

Input: encoder_hidden, labels
Output: averaged loss, final logits

z = init_state()  # positional embeddings or zeros
total_loss = 0

for t = 1 to n_sup:           # outer supervision loop
    for k = 1 to n_latent:    # inner refinement loop
        z = update_step(z, encoder_input)

    logits = lm_head(z)
    total_loss += CrossEntropy(logits, labels)

return total_loss / n_sup, logits
```

**Key Insight:** Unlike standard seq2seq training that supervises only the final output, deep supervision forces every intermediate state to be predictive. This encourages the model to learn incremental refinement rather than deferring all computation to the final step.

## 4. Non-Autoregressive Inference

At inference time, TRM generates outputs in a single parallel pass per iteration (non-autoregressive), then refines through multiple iterations:

```
Algorithm: TRM Inference

Input: prompts, tokenizer, max_steps
Output: decoded predictions

encoder_hidden = base_model.encoder(prompts)
z = init_state(target_length)

for t = 1 to max_steps:
    for k = 1 to n_latent:
        z = update_step(z, encoder_hidden)

    tokens = argmax(lm_head(z))  # parallel decode

    if use_halt and halt_probability(z) >= threshold:
        break

return tokenizer.decode(tokens)
```

**Properties:**
- **O(1) decoding passes:** Unlike autoregressive generation with O(n) sequential steps
- **Iterative refinement:** Multiple outer steps allow correction of initial predictions
- **Optional early stopping:** Halt head can learn to terminate when confident

## 5. Configuration Reference

Training configuration (`training.trm`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `False` | Enable TRM training |
| `n_sup` | `16` | Outer supervision steps |
| `n_latent` | `2` | Inner update steps per supervision |
| `num_heads` | `8` | Attention heads (TrmModule only) |
| `ff_mult` | `4` | FFN multiplier (TrmModule only) |
| `dropout` | `0.0` | Dropout rate |
| `update_scale` | `1.0` | State update interpolation (1.0 = full replace) |
| `max_target_length` | `800` | Maximum output positions |
| `label_smoothing` | `0.0` | Cross-entropy label smoothing |
| `use_decoder_module` | `True` | Use GRU variant (vs attention) |
| `freeze_encoder` | `True` | Freeze base model encoder |
| `joint_training` | `False` | Train standard decoder alongside TRM |
| `joint_trm_weight` | `0.5` | TRM loss weight when joint training (1.0 = TRM only) |
| `lr_mult` | `1.0` | Multiplier on base learning rate for TRM parameters |
| `seed_from_decoder` | `False` | Initialize TRM latent from decoder hidden states (teacher-forced labels) |
| `seed_from_decoder_blend` | `1.0` | Blend decoder seed with TRM init (1.0 = full seed) |

Inference configuration (`inference.trm`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `False` | Enable TRM inference |
| `max_steps` | `4` | Maximum refinement iterations |
| `n_latent` | `2` | Inner updates per step |
| `use_halt` | `False` | Enable early stopping |
| `halt_threshold` | `0.99` | Halt probability threshold |
| `use_decoder_module` | `True` | Use GRU variant |
| `trm_only` | `False` | Skip baseline decoder and run TRM-only inference |
| `seed_from_decoder` | `False` | Initialize TRM latent from baseline decoder hidden states |
| `seed_from_decoder_blend` | `1.0` | Blend baseline seed with TRM init (1.0 = full seed) |

## 6. Integration Points

**Training (`training_worker.py:1244-1273`, `3802-3881`):**
- TRM module attached to `base_model` as `trm_decoder_module` or `trm_module`
- Loss computed via `trm_decoder_forward_train()` or `trm_forward_train()`
- Encoder optionally frozen to train only TRM weights (applies to the GRU decoder path)
- Standard seq2seq decoder is **not** used during TRM training by default; gradients flow to TRM weights and the
  encoder (if unfrozen). For the attention-based TRM, the base `lm_head` is reused and can be updated. For the
  GRU TRM decoder, its own `lm_head` is trained (initialized from the base model). When `joint_training` is
  enabled, standard decoder loss is mixed with TRM loss using `joint_trm_weight` so both decoders are trained.
  If `seed_from_decoder` is enabled during training, the TRM latent state is initialized from decoder hidden
  states produced by teacher-forced labels.

**Inference (`inference_worker.py:322-434`, `2205-2291`):**
- `TrmContext` class manages inference state
- Integrated as Stage 1 of two-stage refinement (`refine_mode="latent"` or `"both"`)
- Checkpoints saved as `trm_decoder_state.pt` or `trm_state.pt`
- Baseline generation runs first (standard decoder); TRM then generates its own candidate. If the TRM output
  parses as a grid, it replaces the first baseline candidate; otherwise the baseline remains. When `trm_only`
  is enabled, baseline generation is skipped and the TRM output is used even if it is not parseable. When
  `seed_from_decoder` is enabled, TRM initializes its latent state from the baseline decoder hidden states
  (blended by `seed_from_decoder_blend`).

## 7. Design Rationale

The Tiny Recursive Model addresses limitations of standard autoregressive decoding for ARC tasks:

1. **Reasoning over structure:** ARC grids require holistic understanding; TRM's iterative refinement allows the model to revise predictions based on emerging patterns
2. **Parallel efficiency:** Non-autoregressive decode is O(1) in sequence length per iteration vs O(n) for autoregressive
3. **Deep supervision:** Forces intermediate states to be meaningful, preventing the model from deferring all reasoning to the final step
4. **Modularity:** Frozen encoder + lightweight TRM decoder allows efficient fine-tuning

## References

- Original TRM: [arXiv:2510.04871](https://arxiv.org/abs/2510.04871)
- Trelis Research TTT Adaptation: [trelis.com/arc-agi-2](https://trelis.com/arc-agi-2/)
