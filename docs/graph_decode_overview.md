# Graph Decode Overview

## Activation Path
- The `graph_constraints.rule` block controls the deterministic validator, while `graph_constraints.neural` toggles the prompt-aware model (`src/modules/config/model_configs/codet5_small.py:26`). Each can be enabled independently, and the legacy `graph_decode` / `graph_nn_decode` keys are still populated for backward compatibility.
- When prediction starts, the orchestrator copies the `graph_decode` block into the worker generation settings, ultimately setting `GenerationConfig.use_graph_decode` and `GenerationConfig.graph_decode_enforce_header` (`src/modules/inference_worker.py:1258`, `src/modules/inference_worker.py:1260`).
- During HuggingFace `generate`, `_build_graph_processor` instantiates an `ArcDecodeGraph` and wraps it inside `GraphConstrainedLogitsProcessor`; the processor is appended to the logits processor list whenever `use_graph_decode` is true (`src/modules/inference_worker.py:303`, `src/modules/inference_worker.py:948`, `src/modules/inference_worker.py:1022`).

## Runtime Behaviour
- `GraphConstrainedLogitsProcessor` maintains a `SequenceGraphState` per beam that caches the active decode state, accumulated plaintext, and the most recent input length to avoid reprocessing unchanged prefixes (`src/modules/generation/graph_logits_processor.py:18`).
- Each generation step decodes the full prefix (skipping repeats) and streams only the new fragment through the ARC-specific state machine (`graph_logits_processor.py:46`).
- `ArcDecodeGraph` enforces the canonical header order: total cells → height → width → palette → rows → optional terminating period (`src/modules/decode_graph.py:11`). All characters must be decimal digits or spaces, with a trailing `.` permitted only at the end (`src/modules/decode_graph.py:81`).
- Palette symbols must be unique digits, and the grid must introduce them in the same order they appear in the palette; every palette entry has to occur somewhere in the body before completion (`src/modules/decode_graph.py:145`, `src/modules/decode_graph.py:163`, `src/modules/decode_graph.py:176`).
- Header validation still populates expected dimensions and rejects incompatible totals when `enforce_header_consistency` is set (`src/modules/decode_graph.py:206`).
- When the graph encounters an impossible transition it flags the beam, logs a debug counter, and masks logits to `-inf` while keeping EOS available so the beam terminates cleanly (`src/modules/generation/graph_logits_processor.py:63`, `src/modules/generation/graph_logits_processor.py:96`).
- If `graph_nn_decode` is active and a trained checkpoint is available, `GraphNNSequenceValidator` scores partial sequences with the learned model and masks beams whose confidence drops below the configured threshold after a minimum decoded length (`src/modules/generation/graph_nn_processor.py:6`).

## Current Limitations
- The processor decodes the full sequence on every call, so the cost grows with sequence length and beam count.
- Once a violation occurs, the implementation cannot recover because it only exposes EOS after failure; partial constraints (masking only invalid tokens) are not attempted.
- Symbol candidates now honour the full tokenizer palette (digits and alphabetic characters), so multi-character tokens decoded from the model are accepted as long as they resolve to valid ARC symbols.
- Rejection tracking lives in memory and is only surfaced through debug logging; there is no structured metric for monitoring mask rates.
- The neural validator currently operates on sanitized character streams; it does not leverage richer grid structure beyond linear adjacency which limits expressiveness.
- Power sampling remains compatible with both constraint types; enabling either constraint does not alter sampling weights, though the neural validator relies on the same TTT dataset that power sampling draws from.

## Improvement Opportunities
1. **Incremental decode of appended tokens**: Cache tokenization state so we only decode the new suffix instead of the entire prefix on each call; this is especially helpful for large beams.
2. **Selective masking**: Translate the graph's allowed characters back to token IDs and suppress only invalid logits, giving the beam a chance to stay live instead of forcing EOS immediately.
3. **Structured metrics**: Emit rejection counters (and header mismatch reasons) to the session logger or telemetry sink so operators can monitor constraint behaviour outside of debug logs.
4. **Tokenizer-aware palette hints**: Allow configs to describe multi-character color tokens (if any) so the graph can admit them explicitly instead of rejecting non-digit outputs by default.
5. **Neural architecture upgrades**: Explore richer message-passing (e.g., row/column graphs, palette nodes) or transformer-style decoders to capture longer-range dependencies beyond the current line-graph approximation.
6. **Config ergonomics**: Promote per-mode defaults (train vs inference) and document safe combinations in the model config, so teams can enable graph decoding for inference without toggling general settings manually.
