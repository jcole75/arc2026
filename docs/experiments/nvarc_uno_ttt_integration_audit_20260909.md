# NVARC 4B TTT to Uno integration audit

**Date:** 2026-09-09
**Scope:** read-only audit of the NVARC Qwen3-4B step93000 lifecycle and the
pinned Nano-Uno runtime. This document also defines a CPU-only contract for a
future teacher-plus-proposal adapter implementation. No runtime source, model,
adapter, or GPU job was changed by this audit.

## Decision

The existing Uno gated-draft adapter is not a matched post-TTT NVARC solver.
NVARC test-time training changes the PEFT teacher that supplies prefill,
seed, generated, and verification logits. The current Uno adapter is applied
only to draft noise rows while prefill, seed, and verification use the frozen
base. Using the current adapter after NVARC TTT would therefore substitute a
different teacher rather than accelerate the same solver.

The next implementation gate should preserve both roles:

1. a TTT teacher adapter applied on every teacher row; and
2. the separately trained proposal adapter applied only to draft noise rows.

There is a **go** decision for a bounded correctness proof and CPU contract
tests. There is no production speed or ARC-quality claim until AR and Uno use
the same post-TTT teacher on a real task.

## Source evidence

### NVARC changes the live teacher

The extracted NVARC solver loads a 4-bit base by default, uses PEFT targets
`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`,
and sets `full_finetuning=False` ([`external/nvarc_notebook/arc_solver.py:858-886,952-971`](../../external/nvarc_notebook/arc_solver.py)). It snapshots the initial
adapter ([`983-984`](../../external/nvarc_notebook/arc_solver.py)), restores it
before each puzzle ([`1053-1057`](../../external/nvarc_notebook/arc_solver.py)),
switches to training, runs TTT, unwraps the model, and switches back to
inference ([`1061-1064,1114-1120`](../../external/nvarc_notebook/arc_solver.py)).
The same adapted `model` is then passed to `inference_turbo_dfs`
([`1220-1229`](../../external/nvarc_notebook/arc_solver.py)). Thus the NVARC
adapter participates in the teacher computation throughout inference.

There is an additional scale-compatibility blocker. NVARC constructs its
adapter with `r=64`, `lora_alpha=64`, and `use_rslora=True`
([`arc_solver.py:910-920`](../../external/nvarc_notebook/arc_solver.py)). The
reference PEFT implementation uses `alpha / sqrt(r)` when `use_rslora` is
true and `alpha / r` otherwise ([`layer.py:274-279`](/home/jcole75/arc2026/work/runtime/llada_ttt_local3090_transformers457_peft020/overlay/peft/tuners/lora/layer.py)). Therefore the NVARC teacher scale is `64 / sqrt(64) = 8`.
Uno's current loader unconditionally computes `alpha / rank`
([`utils/lora.py:125-131`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/utils/lora.py)), which would apply scale `1` to that
teacher adapter: an eight-fold delta shrink. A direct TTT-adapter load is
invalid until this metadata is preserved. The existing proposal adapter is a
separate case: its config has `r=8`, `lora_alpha=16`, and no `use_rslora`
flag, so the default `alpha / r = 2` agrees with the current loader
([`adapter_config.json`](/media/jcole75/8T/arc2026-runs/nvarc_uno_bf16_canary_20260909/adapter/adapter_config.json)).

### Current Uno applies one gated role

Uno loads base weights and the optional adapter during `ModelRunner`
construction, then warms up, allocates KV cache, and captures graphs
([`nano_vllm_uno/engine/model_runner.py:103-122`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/engine/model_runner.py)). The
configuration documents that `gated_lora_path` applies only to draft noise
rows; seed, verify, prefill, and AR rows use the base
([`nano_vllm_uno/config.py:45-71`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/config.py)).

`TwoPassDecoder.draft_stage` sets the first seed row's LoRA mask to zero and
enables the mask on noise rows ([`two_pass_decoding.py:253-282`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/engine/two_pass_decoding.py)).
`verify_stage` calls `run_block` without a LoRA mask
([`330-355`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/engine/two_pass_decoding.py)), and prefill explicitly sets
`lora_enabled=False` ([`model_runner.py:336-380`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/engine/model_runner.py)).

The loader reads an adapter from files and maps it into fused QKV and MLP
modules at construction ([`utils/lora.py:29-78,121-187`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/utils/lora.py)). There is no request-time
adapter replacement. `LLMEngine` constructs the model runner in `__init__`
and only exposes shutdown after that ([`engine/llm_engine.py:30-120`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/engine/llm_engine.py)); the base loader itself is a
checkpoint-file loader ([`utils/loader.py:15-55`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/utils/loader.py)).

### Why loading two ordinary LoRA files is insufficient

`LinearBase` currently has one `lora_enabled` context flag and one row mask.
All loaded slices use that same mask ([`layers/linear.py:106-109,181-196,241-307`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/layers/linear.py)). Loading a teacher slice and a proposal slice into the existing list would apply both to the same rows. It cannot express “teacher on all rows plus proposal on noise rows.”

## Integration choices

### A. Merged adapted teacher: correctness candidate

For a minimal semantic proof, run one TTT task with a non-4-bit BF16 base,
merge the resulting PEFT teacher adapter into a full adapted base checkpoint,
and run both the AR control and Uno against that exact adapted base. Keep the
proposal adapter separate and gated in Uno.

This is a candidate architecture proof, not an exact reproduction of the
deployed NVARC configuration: current NVARC defaults to 4-bit loading. Merging
into or exporting from a quantized PEFT model may change the teacher numerics
and must be measured against the original adapted HF model. Do not call this a
4-bit result without a matched comparison.

### B. Two-role resident LoRA: efficient target

The efficient target is two fixed-shape runtime slots:

* `teacher_lora`: applied unconditionally to prefill, AR, draft, and verify;
* `proposal_lora`: applied only where the draft noise row mask is one.

The runtime would need separate loader destinations and separate accumulation
paths. The teacher path must be active even when the current context has
`lora_enabled=False`; the proposal path must retain the existing noise mask.
For a fixed rank and tensor shape, post-TTT A/B tensors could be copied into
resident buffers in place. The copy must complete before the next request,
all sequences and KV/prefix state must be discarded, and an adapter version
must be recorded. A rank, target-module, dtype, or shape change requires a
fresh capture rather than an in-place refresh.

This avoids reloading the 4B base and recapturing graphs per task, but it adds
the teacher LoRA projection cost to every row. It is the only path here that
both preserves QLoRA-style TTT semantics and has a chance to retain Uno's
resident-engine advantage.

### C. Dense in-place base refresh: do not use as the first path

Directly copying merged teacher weights into the native Uno model is not
currently supported. The loader handles checkpoint construction and fused or
quantized weight loading, while the engine has no safe base-weight refresh or
KV/graph invalidation API. Dequantize, merge, re-quantize, cache invalidation,
and graph recapture would be a separate implementation and could cost more
than the saved decode time.

## CPU-only teacher/proposal contract

This is a design and test specification, not an implementation. Use a tiny
deterministic linear model on CPU with vocabulary size 16, teacher rank 2, and
proposal rank 1. No checkpoint, tokenizer download, CUDA, or repository model
is needed.

For input rows `x`, teacher delta `T(x)`, proposal delta `P(x)`, and proposal
mask `m`:

```text
y_base = base(x)
y_expected = y_base + T(x) + m[:, None] * P(x)
```

The contract tests should cover:

1. **Teacher coverage:** with proposal tensors zero, changing teacher tensors
   changes clean seed, prefill, AR, draft, and verify outputs.
2. **Proposal gating:** changing proposal tensors changes noise rows only;
   clean seed, prefill, AR, and verify rows remain unchanged.
3. **Composition:** two-role output equals the direct formula above for mixed
   clean/noise batches and for all-zero/all-one masks.
4. **No accidental role mixing:** teacher and proposal checkpoints route to
   distinct slots; target-module, rank, dtype, and shape mismatches fail
   closed.
5. **Scale compatibility:** a config with `r=64`, `lora_alpha=64`, and
   `use_rslora=true` must produce scale `8`; a config with `r=8`,
   `lora_alpha=16`, and the default/non-RS behavior must produce scale `2`.
   The test must compare the resulting `B @ A` delta with the reference PEFT
   formula and fail if `use_rslora` is silently ignored.
6. **Pattern handling:** if `rank_pattern` or `alpha_pattern` is present,
   route the per-module values or reject the adapter explicitly. Never apply
   one global scale while claiming the teacher adapter is equivalent.
7. **Refresh safety:** copying a new teacher adapter into the same-shaped
   buffers changes subsequent outputs while preserving object identity; a
   shape/rank change is rejected as requiring recapture.
8. **Cache invalidation contract:** an adapter version increment invalidates
   all active sequences and cached prefixes before the next request. A stale
   sequence must fail rather than decode with the prior teacher version.
9. **Reference AR:** proposal disabled or zeroed produces the same logits and
   greedy token IDs as a reference CPU implementation of `base + teacher`.
10. **Finite and deterministic behavior:** repeated runs with the same tensors,
   mask, and seed match exactly and produce finite outputs.

The CPU fixture should also expose a per-row trace containing
`teacher_applied`, `proposal_applied`, `adapter_version`, and `cache_version`.
This makes the all-row teacher requirement testable before any CUDA graph or
checkpoint work.

## Bounded CPU source-fork prototype (2026-09-09)

The first executable step is now implemented in a separate source fork. The
reproducible patch script is
[`scripts/experimental/prepare_uno_dual_adapter_cpu_20260909.py`](/home/jcole75/arc2026/scripts/experimental/prepare_uno_dual_adapter_cpu_20260909.py).
It copies only the four required Python sources from the pinned Uno tree into
`/media/jcole75/8T/arc2026-runs/uno_ttt_dual_adapter_cpu_20260909/source` and
refuses to patch the pinned tree in place. The fork receipt records the input
and output file hashes.

[`tests/test_nvarc_uno_dual_adapter_cpu_20260909.py`](/home/jcole75/arc2026/tests/test_nvarc_uno_dual_adapter_cpu_20260909.py)
imports the copied real `ReplicatedLinear`, `QKVParallelLinear`, and LoRA
loader classes. Four CPU tests pass with `CUDA_VISIBLE_DEVICES=''`: teacher
delta is unconditional across rows even when proposal gating is disabled;
proposal delta remains noise-mask gated; fixed-shape teacher refresh preserves
the existing A/B buffer addresses and rejects shape changes; and the real
loader routes teacher and proposal adapters to separate slots. The loader test
also verifies PEFT-compatible RS-LoRA scaling (`alpha / sqrt(r)`) and explicit
rejection of unsupported `rank_pattern` and `alpha_pattern` metadata, nonfinite
`lora_alpha`, and non-boolean `use_rslora`. Test forks and adapter fixtures are
created in a unique temporary directory on 8T, leaving the canonical fork
unchanged.

Teacher refresh rejects a scaling change before copying either tensor, because
changing alpha in place would invalidate a captured graph's constants. A
same-scaling refresh updates the existing buffers; a rank/shape or scaling
change requires recapture.

This proves only the linear/loader semantics in the copied source. It does not
construct an engine, load a checkpoint, exercise CUDA graphs, invalidate KV or
prefix caches, or establish inference compatibility, ARC quality, or speed.
The remaining integration gate is to thread the teacher slot through every
teacher/prefill/verification path, refresh it at a safe adapter-version
boundary, and run one matched adapted-teacher task with proposal disabled
before enabling the proposal slot.

## Tiny runtime gate prepared (2026-09-09)

The bounded runtime gate is prepared by
[`scripts/experimental/prepare_nvarc_uno_tiny_gpu_gate_20260909.py`](/home/jcole75/arc2026/scripts/experimental/prepare_nvarc_uno_tiny_gpu_gate_20260909.py)
and runs through
[`scripts/run_nvarc_uno_tiny_gpu_correctness_gate_20260909.py`](/home/jcole75/arc2026/scripts/run_nvarc_uno_tiny_gpu_correctness_gate_20260909.py).
Preparation creates a fresh full source copy on 8T and a frozen
`SOURCE_MANIFEST.json`; it refuses to mutate an existing fork. The only new
runtime wiring adds `teacher_lora_path` to `Config` and loads that adapter with
`role="teacher"` after base weights and before `warmup_model()`/graph capture.
The proposal adapter remains `role="proposal"` and retains its row mask.

The GPU phase is intentionally separate from ARC evaluation. The revised
`_r2` fork lives at
`/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/source`;
the earlier prepared fork is preserved unchanged. The gate constructs a
random two-layer, vocabulary-16 HF Qwen3 bundle on 8T, writes tiny teacher and
proposal adapters with measurable deltas, and compares three fixed prompts
against both an unadapted HF base and an HF model with the same additive `B@A`
teacher delta. It rejects a missing teacher through that negative control,
requires a measurable teacher effect, checks that a mixed `[seed=0, noise=1]`
mask changes only the noise row, and requires separate CUDA-graph hits for the
zero-mask and mixed-mask calls. The gate explicitly sets four KV blocks so a
tiny test cannot reserve the GPU's remaining memory. `--validate-only` performs
only source-manifest and Python compilation checks. No 4B checkpoint, ARC
labels/queries, download, or GPU run is part of preparation.

The negative control uses the same joint acceptance predicate as the positive
check: logit error must be within tolerance *and* greedy top-1 must match. An
omitted teacher therefore fails the control when either the error exceeds the
threshold or the top-1 token changes, while retaining the requirement that the
measured error is at least half the teacher effect.

The HF teacher reference uses forward hooks that compute the low-rank delta
from each q-projection input and add it to the BF16 projection output; it does
not merge `B@A` into BF16 weights. Run receipts enter `running` before any GPU
phase and preserve the same `started_unix` in terminal status and result files.

The CPU acceptance test is
[`tests/test_nvarc_uno_tiny_gpu_gate_20260909.py`](/home/jcole75/arc2026/tests/test_nvarc_uno_tiny_gpu_gate_20260909.py).
The actual CUDA gate remains unrun pending root dispatch; no speed or ARC
quality claim should be made until its result is preserved.

## Timing audit and next gate

The completed synthetic grid benchmark is useful for compatibility only. At
concurrency 1, AR and Uno were both exact on 15/15 copies; generation was
101.72 s versus 28.73 s, with 1.00 versus 1.58 accepted tokens per forward.
At concurrency 15, both were again exact on 15/15; generation was 20.82 s
versus 18.58 s, with Uno at 1.6185 accepted tokens per forward.

The c1 cold-start/order effect is plausible but not causally proven. Each cell
uses a fresh engine, AR runs before Uno, and c15 still has separate engine
construction times of 198.66 s and 125.24 s; it is not a warm-cache proof.
The benchmark did not enable runtime decode timing. `Config.decode_timing`
defaults to false ([`config.py:64-67`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/config.py)), and GPU-forward records are only produced when enabled
([`model_runner.py:428-466,493-506`](/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source/nano_vllm_uno/engine/model_runner.py)). The measured generation wall therefore includes
scheduler, Python, synchronization, and first-use effects.

The next gate is:

1. finish the CPU contract tests above;
2. run one matched real ARC task using an adapted teacher, first with proposal
   disabled, then with the proposal adapter;
3. compare HF adapted-teacher logits/tokens, AR-control tokens, and Uno
   teacher-plus-proposal tokens, retaining TTT, adapter transfer, engine
   construction, graph capture, decode, and rescoring timings;
4. separately repeat the AR/Uno timing control with order-balanced warm runs
   and `decode_timing=True`, retaining `cuda_graph_hit`, block length, GPU ms,
   and exposed non-model wall time.

No ARC quality, speed, or solves-per-hour claim should be made from the
current proposal-only synthetic run.
