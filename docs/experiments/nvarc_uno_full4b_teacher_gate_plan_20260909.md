# NVARC 4B post-TTT teacher equality gate

**Status:** prepared for root review; no GPU launch was made by this preparation.

**Subsequent evidence:** the missing teacher export has now completed and passed
root tensor verification. See [the verified export report](nvarc_uno_teacher_export_verified_20260909.md).
The completed export uses a corrected, frozen profile-derived copy with the
intended rank/alpha/optimizer settings. The statements below about the missing
adapter describe the original preparation boundary, not current availability.
Full4B transfer equivalence remains pending, particularly the FP32 adapter versus
BF16 runtime-adapter precision difference.

The local three-item NVARC profile did **not** save a post-TTT adapter. Its
extracted solver sets `save_strategy="no"`, restores the initial adapter before
each group, and deletes the trainer after `trainer.train()`
([`arc_solver.py:430-448,502-536`](/media/jcole75/8T/arc2026-runs/uno_nvarc_qwen3_4b_stage_profile3_20260908.extract/arc_solver.py)).
The profile root contains decoded outputs, timing files, `submission.json`, and
`summary.json`; it has no `adapter/` directory. The `summary.json` also records
an empty `initial_adapter_path`.

The only saved 4B adapter is
`/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909/adapter`. It is
the separate proposal adapter: rank 8, alpha 16, all seven projection suffixes,
and no `use_rslora` field, so its scale is the ordinary `16/8 = 2`. It must not
be used as the NVARC teacher.

The reproducible CPU-only preparation is
[`prepare_nvarc_uno_full4b_teacher_gate_20260909.py`](/home/jcole75/arc2026/scripts/prepare_nvarc_uno_full4b_teacher_gate_20260909.py).
The current prepared bundle is
`/media/jcole75/8T/arc2026-runs/nvarc_uno_full4b_teacher_gate_20260909_prepared_v2`.
Its `PLAN.json` binds the prior AR checkpoint receipt, the r2 teacher-enabled
Uno source manifest, the proposal adapter, and three leave-one-out fixtures
made only from training pairs. Preparation and `--validate-only` pass with
`CUDA_VISIBLE_DEVICES=''`; no model weights were loaded.

## Exact teacher contract

The canonical NVARC source sets rank 64, alpha 64, `use_rslora=True`, and the
seven targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
and `down_proj` ([`external/nvarc_notebook/arc_solver.py:862-920`](../../external/nvarc_notebook/arc_solver.py)). PEFT RS-LoRA therefore uses

```text
scale = alpha / sqrt(rank) = 64 / sqrt(64) = 8.
```

The teacher export must contain exactly 36 layers × 7 projections × A/B = 504
tensors, using Uno names such as
`model.layers.17.self_attn.q_proj.lora_A.weight`. Its config must explicitly
contain `r=64`, `lora_alpha=64`, `use_rslora=true`, the seven targets, and no
`rank_pattern`, `alpha_pattern`, embeddings, or LM-head tensors. The Uno loader
in the reviewed r2 fork computes the RS scale and routes the teacher role
separately ([`utils/lora.py:125-189`](/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/source/nano_vllm_uno/utils/lora.py)).

The profile3 extraction is unsuitable as an export source even though it used
BF16: it hardcodes alpha 128 at
[`arc_solver.py:452-462`](/media/jcole75/8T/arc2026-runs/uno_nvarc_qwen3_4b_stage_profile3_20260908.extract/arc_solver.py),
which would produce scale 16 under RS-LoRA. The canonical source must be used
in a fresh export copy with the intended settings.

## Smallest worthwhile next run

1. Root creates a fresh extraction/output directory on 8T. The pinned source,
   profile3 output, and prior canary remain untouched.
2. Run the canonical NVARC solver in
   `/home/jcole75/arc2026/work/runtime/nvarc93k-kaggle2025-py311/venv/bin/python`
   with local files only, `NVARC_LOAD_IN_4BIT=0`, BF16 base weights,
   `NVARC_LORA_R=64`, `NVARC_LORA_ALPHA=64`, `NVARC_ENABLE_EMBED_LORA=0`, and
   `NVARC_ATTN_IMPLEMENTATION=sdpa`. Use the prepared train-only fixture for
   `aa4ec2a5` first: two support pairs train the adapter and the held-out third
   training pair is the generated-input fixture. Its known output is retained
   host-side only for optional later scoring; it is never passed to inference.
3. Immediately after `trainer.train()` and model unwrap, export the PEFT A/B
   state before resetting the adapter or beginning another group. Normalize
   PEFT prefixes to the Uno names, write `adapter_model.safetensors` and an
   explicit `adapter_config.json`, then record every tensor shape, SHA-256,
   optimizer settings, training rows, and task ID. This is the missing step in
   profile3.
4. Load the same BF16 checkpoint and exported adapter in a plain HF reference.
   First compare the authentic PEFT forward with an explicit additive
   `base(x) + B(A(x)) * 8` reference over the fixture prompts. This catches
   key ordering, orientation, dtype, and RS scaling errors before Uno is run.
5. Load the same checkpoint and teacher adapter in the r2 teacher-enabled Uno
   fork with `/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python`.
   Run teacher-only first (`gated_lora_path` omitted), with the same greedy
   decoding, prompt tokens, EOS, and max length as HF. Compare per-token IDs,
   EOS/cap termination, and max logit error at the tested rows. The teacher is
   installed before warmup and graph capture in the fork
   ([`model_runner.py:113-130`](/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/source/nano_vllm_uno/engine/model_runner.py)).
6. Only after teacher-only equality passes, repeat with the existing rank-8
   proposal adapter. Require clean seed/prefill/verify rows to equal
   teacher-only and require a measurable difference on noise rows. Record
   separate graph hits for all-clean and mixed masks. This checks role
   composition; it is still not an ARC score or speed test.
7. If the primary task passes, repeat the same export/equality procedure for
   `8e5c0c38` and `6e4f6532` from `TRAIN_ONLY_FIXTURES.json`. Do not turn the
   first successful task into a quality or throughput claim.

## Runtime and quantization boundary

The local checkpoint is a 36-layer `Qwen3ForCausalLM` with vocab size 16,
BF16 config, and two dense safetensors shards. The prepared plan reuses the
verified shard hashes from
`/media/jcole75/8T/arc2026-runs/nvarc_uno_ar_canary_20260909_retry2/PLAN.json`
without rereading the multi-gigabyte files.

Canonical NVARC defaults `NVARC_LOAD_IN_4BIT=True`
([`arc_solver.py:861-862`](../../external/nvarc_notebook/arc_solver.py)). The
profile3 extraction forced `load_in_4bit=False`, BF16, and SDPA. The first
teacher equality gate intentionally uses the same BF16 dense setting in both
HF and Uno so that a numerical mismatch is attributable to adapter transfer.
This is a **BF16 transfer gate**, not evidence that a 4-bit deployed NVARC
teacher is equivalent. A separate quantized gate is required before applying
the result to the competition configuration.

The prepared plan preserves the venv launcher paths rather than resolving them
to their uv-managed symlink targets. All generated data, adapter exports, and
receipts belong on 8T. Root owns the shared local3090 research lock and GPU
dispatch.

## Acceptance and stop conditions

The gate passes only if all of the following are recorded:

- teacher config and 504 tensors match the exact rank-64/all-seven/RS contract;
- HF PEFT and explicit additive HF teacher agree in logits within the fixed
  tolerance and greedy top-1 IDs match;
- Uno teacher-only agrees with the HF additive teacher on every selected
  fixture prompt and generated sequence;
- proposal-enabled clean rows remain equal to teacher-only, while noise rows
  show a measurable proposal effect and both graph paths are exercised;
- all outputs terminate by EOS or are explicitly marked capped, with no hidden
  query outputs or solution labels opened by the worker.

Any failure in key normalization, RS scaling, model dtype, teacher coverage,
or clean-row equivalence stops the experiment. No ARC score, solves-per-hour,
or speed claim follows from this gate. If equality passes, the next separate
experiment is a matched 4-bit teacher gate and then one real NVARC task with
TTT, resident adapter refresh, and whole-pipeline timing.
