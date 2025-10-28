# Prompt-Aware Graph Neural Decoder

## Goal
- Enrich decoding constraints with task-aware signals so the model can learn which grid completions make sense for a particular ARC prompt/augmentation rather than relying only on global format checks.

## Design Sketch
- **Feature Capture**
  - Use the base model’s encoder (T5-style) to embed the prompt for each TTT item.
  - Record metadata such as `task_key`, augmentation descriptor, difficulty tags.
  - Hash metadata into numeric vectors so the constraint model can specialise per task/augmentation.
- **Dataset Assembly**
  - Store `(prompt_embedding, metadata_vector, output_text, label)` tuples where label is 1 for reference outputs and 0 for generated/mutated negatives.
  - Reuse deterministic corruptions plus model generations as negative examples.
- **Model Architecture**
  - Character branch: reuse the digit/space graph encoder to process output text.
  - Prompt branch: dense projection of encoder mean pooling.
  - Metadata branch: small MLP over hashed task/augmentation identifiers.
  - Fusion: concatenate branches, followed by non-linear head to predict validity score.
  - Optional cross-attention (future work) for aligning grid rows with prompt tokens.
- **Training Schedule**
  - Trigger after TTFT completes; load the freshly fine-tuned model from `RELOAD_PATH`.
  - Optimise BCE/focal loss for a few epochs; checkpoint weights next to the fine-tuned model.
  - Persist training metrics (loss/accuracy, positive counts) for observability.
- **Inference Integration**
  - Before calling `generate`, compute prompt embeddings with the same encoder.
  - Build metadata vectors from `task_key` + decoder/augmentation info.
  - Instantiate a logits processor that queries the neural decoder each step; mask beams whose confidence falls below the configured threshold once enough characters have been decoded.
  - Cache helpers per checkpoint and reuse across batches.
- **Fallbacks / Guards**
  - If embeddings or checkpoints are missing, gracefully disable neural constraints and fall back to deterministic graph decode.
  - Provide watchdog logging for missing prompts, size mismatches, and load failures.

## Implementation Status
- ✅ Added metadata passthrough for TTT datasets and inference payloads.
- ✅ Implemented prompt-aware graph NN training that loads encoder features, fuses metadata, and saves prompt/metadata dimensions.
- ✅ Wired `_finalize_ttt_with_graph_nn` to train during TTFT and push checkpoints/thresholds into inference settings via `graph_constraints.neural`.
- ✅ Updated inference worker to compute prompt embeddings on the fly, build metadata vectors, and feed them into a prompt-aware logits processor.
- ✅ Added `prompt_embed_batch_size` and `prompt_embed_device` knobs so prompt embedding extraction can be throttled or redirected to CPU when GPU memory is limited.
- ✅ Extended tests covering deterministic graph constraints and neural scaffold smoke paths.
- ⏳ Future work: richer cross-attention fusion, structured telemetry, causal LM support.
