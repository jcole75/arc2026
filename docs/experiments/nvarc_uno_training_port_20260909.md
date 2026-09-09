# NVARC Qwen3-4B Uno training-port feasibility

Date: 2026-09-09
Scope: bounded, read-only source audit; no GPU run, model download, or source/model mutation was performed.

## Decision

An ordinary HF `Qwen3ForCausalLM` with an explicit block attention mask is sufficient for a **small AR-conditioned parallel-denoising pilot**, provided the pilot supplies the missing paired layout itself: duplicated clean/noisy rows, explicit row metadata, position IDs, a per-row additive/block mask, and a LoRA gate that is active only on the noisy rows.

It is **not** sufficient to run the released Uno trainer unchanged. The trainer is written against an SDAR-style model contract. Simply setting `config.block_size`, passing a rectangular `attention_mask`, or changing the model type will not satisfy that contract. Reproducing the released Uno layout and lossless decoding behavior would require a target-specific SDAR-compatible wrapper/fork around the NVARC Qwen3 model.

Recommendation: park a full SDAR fork. If this idea is still worth one bounded experiment, implement the minimal Qwen3 port below and stop if the interface smoke test or a short training canary fails. Keep this separate from the active AR compatibility canary.

## Evidence inspected

### Target NVARC checkpoint

`/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle/config.json`

- `architectures: ["Qwen3ForCausalLM"]`, `model_type: "qwen3"`.
- 36 layers, hidden size 2560, intermediate size 9728, 32 attention heads, 8 KV heads, head dimension 128.
- `vocab_size: 16`, `eos_token_id: 15`, `torch_dtype: bfloat16`.
- The checkpoint index reports 3,633,593,856 parameters and 7,267,187,712 bytes.
- The tokenizer has digits 0–9, newline, `user`, and `assistant`; IDs 13–15 are end-of-text/pad, im-start, and im-end. There is no dedicated diffusion mask token.

This is a normal Qwen3 causal model with a compact ARC vocabulary, not a released Uno/SDAR checkpoint.

### Pinned Uno source

Source root: `/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source`
Commit: `b1cb7af9eda01342cc4e861ec2b135acf810c6d7`.

Relevant files and symbols:

- `training/modeling.py`, `validate_uno_model`, `configure_uniform_noise`, `prepare_uno_layout`, and `run_prepared_uno_forward`.
  - `validate_uno_model` requires `prepare_for_bd_training`, the nested `model`, and `lm_head`.
  - It also requires modeling-module helpers `modify_padded_position_ids_2d` and `calculate_token_nums`, plus `base_model.config.block_size`.
  - `prepare_uno_layout` uses those SDAR helpers to make the alternating clean/noisy layout and region metadata.
  - `run_prepared_uno_forward` temporarily replaces the model forward and expects the decoder to consume concatenated IDs, custom positions, and `flex_attention_mask` with `use_cache=False`, then exposes hidden states.
- `training/trainer.py`, `UnoTrainer.__init__` and `compute_loss`.
  - The trainer validates the above contract, selects a curriculum block size, calls `prepare_uno_layout`, then calls `prepare_for_bd_training` and expects the six-item tuple `(concatenated_ids, concatenated_positions, flex_attention_mask, noised_positions, _, p_mask)`.
  - It separates noisy and clean hidden states, applies the tokenwise LoRA gate to the noisy region, and uses clean hidden states as the teacher and noisy hidden states as the student.
- `training/losses.py`.
  - The CE/KL/TV losses and `project_hidden_states` are vocabulary-agnostic, so a 16-token head is not itself a blocker.
  - The label shift and selected hidden-state logic assume the prepared position/region metadata.
- `training/curriculum.py`.
  - `set_model_block_size` requires `config.block_size`; the public curriculum is a large 4096-aligned recipe and should not be copied for a first 4B pilot.
- `training/constants.py`.
  - Defaults and manifest checks are pinned to the released Uno model/tokenizer/OpenThoughts-style data. They must be replaced by an NVARC-specific manifest and ARC training-only data contract.
- `nano_vllm_uno/models/qwen3.py` and `nano_vllm_uno/engine/model_runner.py`.
  - The runtime dispatch accepts `model_type` `qwen3` or `sdar` and can load a Qwen3-shaped target.
  - The runtime still expects Uno’s two-pass proposal/verification path for block sizes greater than one.
- `nano_vllm_uno/utils/lora.py`.
  - Adapter names are limited to `model.layers.<idx>.self_attn.{q_proj,k_proj,v_proj,o_proj}` and `model.layers.<idx>.mlp.{gate_proj,up_proj,down_proj}` (with packed-QKV/GateUP handling). These names match the NVARC Qwen3 projections.
  - Embedding and `lm_head` adapters are not accepted by this loader without extending it.
- `nano_vllm_uno/engine/noise.py` and `sampling_params.py`.
  - Mask noise requires a `mask_token_id > 1`; random-uniform noise samples `[1, mask_token_id)`, so it does not naturally cover all 16 ARC IDs.
  - The target tokenizer has no dedicated mask ID. ID 13 is currently pad/end-of-text and can only be a temporary interface-smoke choice, not a validated semantic choice.

### Released Uno comparison

`/media/jcole75/8T/arc2026-models/uno-qwen3-8B-016d976c/config.json` is `SDARForCausalLM`, `model_type: "sdar"`, hidden size 4096, vocabulary 151936, and has a custom block/mask configuration. It is architecturally and vocabulary-incompatible with the NVARC 4B checkpoint; its adapter cannot be attached to the target.

### Existing NVARC diffusion code

`src/modules/nvarc_notebook_runner.py` contains `_DiffusionBlocksAuxHead` and `_compute_diffusionblocks_aux_loss`. The head predicts a denoised hidden representation during training and projects it through the normal LM head. The source audit found no inference path that consumes this head for parallel proposal/verification decoding. It is therefore useful as evidence that the target can support an auxiliary denoising loss, but it is not evidence of a diffusion speedup.

## Smallest viable port

The least invasive experiment is a new NVARC-specific adapter around the existing HF Qwen3 model, leaving the source runtime untouched until the training interface passes:

1. **Target-specific preparation function.** Construct clean and noised copies of each ARC training sequence, record exact row ranges for clean/noisy/target tokens, and return the six values expected by `UnoTrainer` (or a small NVARC trainer with the same semantics). Do not infer regions later from token values.
2. **Explicit layout and mask.** Build block-local position IDs and a 4-D/additive mask that permits each noisy block to attend to the intended clean context and its allowed within-block context while preventing leakage from future target tokens. A normal left-to-right causal mask does not express this duplicated paired layout.
3. **Plain Qwen3 forward adapter.** Call the Qwen3 decoder directly with the prepared IDs, position IDs, and the installed Transformers-compatible additive mask, `use_cache=False`, and `output_hidden_states=True`. The SDAR monkeypatch in stock `run_prepared_uno_forward` cannot be applied unchanged because the ordinary Qwen3 wrapper has none of the SDAR helpers.
4. **LoRA routing.** Reuse only the seven projection families already understood by `nano_vllm_uno/utils/lora.py`; gate the adapter on noisy rows and keep clean teacher rows frozen. Start with rank 8 or 16. Do not add embedding/head LoRA until the runtime loader is deliberately extended.
5. **NVARC data/tokenizer contract.** Replace the stock model/dataset manifest with ARC training pairs only. Use the existing 16-token tokenizer and never use eval/test answers. For the first shape smoke, ID 13 may stand in as a mask token, but the experiment must mark that choice as provisional and test a dedicated mask-row or alternate corruption representation before drawing quality conclusions.
6. **Short curriculum.** Use a new small plan such as block size 4 followed by 8, a tiny token budget, and one local canary. Do not reuse the released 4096-token, large-global-batch OpenThoughts recipe.

Before any 3090 training, run a CPU/unit smoke that checks: mask dimensions and allowed edges; clean/noisy row counts; position IDs; label shift; noised-region LoRA gate; hidden-state split; finite CE/KL/TV; and no eval/test target enters the batch. Then check that the resulting adapter is loadable by the NVARC runtime. Only after those checks should a short GPU canary be considered.

## Answer to the architecture question

For a **minimal denoising pilot**, ordinary HF Qwen3 plus a correctly constructed explicit block/additive attention mask can satisfy the objective. The essential requirement is the full prepared paired layout and metadata; the mask is only one part of it.

For **stock Uno training or a claim that the released Uno decoding behavior has been reproduced**, the answer is no. The current trainer requires the SDAR helper methods and `block_size` contract, and the current runtime’s block proposal/verification semantics are not supplied by a plain causal forward. A real SDAR-compatible Qwen3 wrapper/fork would be required.

## Go/no-go

**Go for one bounded interface pilot only** if the objective is to test whether a compact Qwen3 can learn a useful parallel denoising proposal. The reusable pieces are real: projection names match, the 16-way head is supported by the loss code, and the runtime recognizes `qwen3`.

**Do not schedule a long training run yet.** The missing layout/helper contract, lack of a mask token, and absence of an inference consumer for the existing NVARC auxiliary head are concrete blockers. If the CPU shape smoke or adapter-load canary fails, park Uno and continue the validated AR path. If it passes, evaluate the pilot on a fixed training-disjoint random15 panel with both score and end-to-end throughput; do not infer a speed benefit from the training loss or from the auxiliary head alone.

## CPU-only proposal-interface prototype

The bounded prototype is in:

- `scripts/experimental/nvarc_uno_cpu_interface.py`
- `tests/test_nvarc_uno_cpu_interface.py`

It uses a randomly initialized, two-layer HF `Qwen3ForCausalLM` with vocabulary size 16. It does not load the NVARC checkpoint, import or change the pinned Uno source, download anything, or use a GPU. The layout is deliberately limited to the semantics that are visible in the pinned `TwoPassDecoder.draft_stage`:

- the clean stream is a normal causal sequence;
- the proposal stream begins with the clean causal seed and then has noise/draft rows;
- proposal rows can attend to the committed clean prefix and their own causal prefix;
- proposal rows cannot attend to future clean target rows;
- the row-gated LoRA mask is zero for every clean row and the proposal seed, and one only for later proposal/noise rows.

The test suite verifies that clean logits match a standalone causal forward, perturbing proposal inputs cannot change clean logits, perturbing a future clean target cannot change proposal logits, the denoising CE is finite, and LoRA gradients are zero for a clean-only loss but nonzero for a proposal loss. Result on 2026-09-08:

```text
pytest -q tests/test_nvarc_uno_cpu_interface.py
3 passed in 2.59s
```

This is a useful mask and gating invariant check, not a complete Uno port. The pinned source does not contain the SDAR model implementation of `prepare_for_bd_training`, `modify_padded_position_ids_2d`, or `calculate_token_nums`, so the prototype intentionally does not claim that its layout is identical to the released SDAR training layout. A real port still needs to decide those missing helper semantics, choose a real corruption/mask representation for the 16-token tokenizer, and prove that the runtime can consume a trained adapter.

## Bounded BF16 LoRA canary prepared (not launched)

The preparation-only launcher is:

`scripts/experimental/run_nvarc_uno_bf16_canary.py`

It is deliberately separate from the pinned Uno source and from the AR
compatibility runner.  The launcher writes its plan and receipts under
`/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909`; it refuses
results or unknown files in an existing output directory and requires the
shared ext4 lease at
`/home/jcole75/arc2026/work/runtime/arc-local3090-research.lock` before a run.
Any GPU run must be invoked with the pinned interpreter recorded in the plan:

```text
/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python \
  scripts/experimental/run_nvarc_uno_bf16_canary.py --run
```

The current plan is `prepared_not_launched`.  It uses the public training
challenge `train` pairs only, excludes exact train-pair overlaps with the
evaluation challenge training pairs, and fixes a salted 128-task training / 16
task validation split.  It additionally skips tasks that have no assistant
output block of four compact tokens, so EOS padding cannot dominate the loss;
the prepared real-data manifest contains 992 eligible tasks and a content
disjoint selected split.  Validation selects one usable block per task and
currently covers all 16 validation tasks.

Each example selects a deterministic block wholly within the assistant output
grid.  For long prompts it retains the final 128-token window ending at the
block and records the original window, assistant-output, and target offsets.
The seed row is excluded from the primary KL/agreement metrics because it is
base-only at runtime; only the three noisy rows contribute to the optimizer
loss.  The loop is fixed at 16 optimizer steps, batch 1, accumulation 4 (64
microbatches), block size 4, random-uniform noise IDs 1 through 12, mask ID 13,
LoRA rank 8/alpha 16, BF16 frozen base, FP32 LoRA parameters, and zero-initialized
LoRA B matrices.  The result receipt records the exact 64 consumed task/pair
entries rather than implying that all 128 training tasks were optimized.

The checkpoint provenance is bound before launch to the hashes in the prior
AR compatibility canary plan at
`/media/jcole75/8T/arc2026-runs/nvarc_uno_ar_canary_20260909_retry2/PLAN.json`;
the two model shard hashes and metadata hashes are carried into the canary
plan.  If that receipt does not match the current small metadata files, the
launcher falls back to hashing the full local checkpoint before admission.
The launcher emits atomic `STATUS.json` updates for model load, validation,
each optimizer step, and adapter export, plus `STARTED.json` and `FAILED.json`
terminal receipts.  It does not run the Nano runtime load test, generate an ARC
score, or claim a throughput result; those remain a separate root-owned step.

CPU preparation and interface tests:

```text
pytest -q tests/test_nvarc_uno_cpu_interface.py tests/test_nvarc_uno_bf16_canary.py
6 passed
ruff check scripts/experimental/nvarc_uno_cpu_interface.py \
  scripts/experimental/run_nvarc_uno_bf16_canary.py \
  tests/test_nvarc_uno_cpu_interface.py tests/test_nvarc_uno_bf16_canary.py
All checks passed
```

## Root GPU pilot observation

Root launched `arc-nvarc-uno-bf16-canary-20260909.service`, invocation
`bb650a4b5c124f5b84c41940ced460f6`, using the pinned runtime and shared GPU lease.
The frozen source/plan receipt is `ROOT_LAUNCH_RECEIPT.json` in the canary output.
All 16 optimizer steps completed: 64 microbatches spanning 22 distinct training
tasks, drawn from 414 eligible pairs in the frozen 128-task training split.

The separate 16-task validation uses three adapter-controlled proposal rows per
task (48 positions). Mean next-token agreement with the frozen clean teacher
rose from 0.3125000 to 0.7083333; mean per-example summed-row KL fell from
12.8382953 to 5.6218839. Pre/post clean teacher logits had maximum absolute
difference 0.0. These are small-sample proposal-learning metrics, not ARC solve
accuracy or measured decoding speed. Cropped contexts further limit transfer
claims: the real-tokenizer audit verified 430 assistant-output windows, 292 of
which cropped the preceding context.

The adapter export subsequently completed successfully (`canary_result.json`),
with 504 runtime-compatible LoRA tensors and no engine-load claim in that
training receipt. The recorded 221.94 seconds covers optimization, post-validation
and export; it excludes model loading and pre-validation and is not an inference
throughput measurement. The root-owned
`arc-nvarc-uno-adapter-smoke-20260909.service` waits for training to exit, requires
a successful result receipt, and then runs separate AR and Uno processes on two
synthetic grid prompts with the actual exported adapter. It retains source and
adapter hashes, token outputs, acceptance metrics and elapsed time. No ARC score
or speedup is established until the inference and subsequent realistic matched
evaluation gates complete.

## Actual adapter runtime check completed

The adapter smoke exited successfully at 2026-09-09 04:35 UTC. Its immutable
`STATUS.json` records `adapter_engine_load_verified: true` and exact token
agreement on both synthetic prompts. The Uno child used the exported adapter;
the control used the same engine with the true autoregressive decoder and no
adapter. Together the prompts produced only 12 grid tokens. AR used 12 sequence
forwards; Uno used 8, averaging 1.5 accepted tokens per sequence forward.

Measured generation times were 10.3703 seconds (AR) and 6.03025 seconds (Uno),
but these tiny cold-start cases do not establish a throughput improvement.
Startup-inclusive times were 448.853 and 46.072 seconds respectively. During
the AR load, the external NTFS disk was heavily occupied and the process was
observed progressing through the weight shards; this is an order/cache/storage
confound, not evidence for a tenfold model speedup. The next prepared experiment
uses 15 synthetic 8x8 grid outputs at concurrency 1 and 15, with separate model
load and generation measurements and explicit output/EOS/truncation checks.
It remains a throughput screening test, not the public-evaluation quality gate.

Evidence: `/media/jcole75/8T/arc2026-runs/nvarc_uno_adapter_smoke_20260909/`
contains `PLAN.json`, `STATUS.json`, both raw output/metric JSON files and logs.
