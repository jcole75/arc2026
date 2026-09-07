# Qwen3.8 Prefix Sliding: L4 port and gate plan

Status: preregistered design; no custom CUDA build has been promoted.

## Objective

Determine whether Prefix Sliding can increase solved ARC tasks per L4-hour without
reducing executable-solver quality.  The intended deployment lane is a direct
`transform(grid)` candidate generator or a bounded reasoning-to-code request.  It
is not assumed to preserve the behavior of the multi-turn OpenCode tool loop.

## Frozen upstream identities

- Paper: `arXiv:2608.26070`, *Prefix Sliding for efficient test-time scaling*.
- Overview repository: `Muennighoff/prefix-sliding`.
- Custom FlashAttention source commit:
  `bd2d1519217a36d97dbdd84cc82ae54cdf0b0530`.
- Custom vLLM source commit:
  `22abbc6ca5f77536aaeb91160667a4684e2bd694`.

## Fail-closed source audit

The upstream branch is not yet a valid L4 implementation.

1. vLLM supplies a per-request `global_lens` tensor when `SWF` is set.
2. The SM90 FlashAttention main loop reads `global_lens`, traverses a second,
   disjoint prefix block range, and supplies `global_len` to the attention mask.
3. The SM80/Ada main loop leaves `sink_token_length=0`, does not supply
   `global_len` to the mask, and only traverses the contiguous local-window block
   range.
4. Passing `global_len` to the SM80 mask alone is insufficient: prefix KV blocks
   below `n_block_min` are never loaded or multiplied.  Such a build can compile
   and run while silently behaving as ordinary sliding-window attention.

Therefore no unmodified ten-hour build is authorized as quality evidence on L4.

## Implementation lanes

### Preferred lane: vLLM 0.28 R-SWA on Triton

Official vLLM `v0.28.0` already contains Reference Sliding Window Attention
(R-SWA): a per-request globally visible prompt prefix, a fixed recent-token
window, gap-block KV eviction, and a Triton unified-attention implementation
that supports SM80-class devices.  This is the same attention set required by
Prefix Sliding and avoids the paper fork's SM90-only FlashAttention path.

The generic runtime path is present, but Qwen3.5/Qwen3.8 full-attention layers
still instantiate ordinary `Attention`.  The reviewable minimal adapter is
`patches/vllm-v0.28.0-qwen3next-rswa.patch`: when `rswa_window` is supplied in
the model config, it substitutes `RSWAAttention` for Qwen's full-attention
layers.  Qwen's recurrent GDN layers remain unchanged.  Launch must force the
`TRITON_ATTN` backend, leave prefix caching disabled, and bind vLLM tag/patch/
model/config hashes.

This lane still requires the numerical attention-mask tests below and a hybrid
Qwen smoke before it can replace the exact Ada-kernel lane.  It is preferred
because it uses a released upstream KV manager and tested gap-eviction contract,
not a newly hand-written cp.async pipeline.

### A. Exact Ada kernel port

Port the SM90 two-range behavior to the SM80 cp.async pipeline:

- process the normal local-window range;
- drain/re-prime the pipeline without carrying stale K/V stages;
- process `[0, min(ceil(global_len / block_n), n_block_min))` exactly once;
- pass `global_len` into `flash::Mask` for both ranges;
- preserve causal/right masking and exclude the skipped middle interval;
- support prefix lengths that are zero, partial-block, block-aligned, overlap the
  local window, or cover the whole available context.

The port must not fall back to computing every middle block, because that would
be correct but would erase the expected speed benefit.

### B. llama.cpp context-shift approximation

Current llama.cpp already exposes `--context-shift`, request `n_keep`, and
`n_discard`.  It can retain the original prompt and recent generated tokens while
evicting an old middle region.  This is a useful low-cost quality probe but is not
the paper's exact method: llama.cpp shifts retained token positions backward,
whereas Prefix Sliding continues positional encoding, and shifting starts only
when the context fills.  It must be reported as an approximation and cannot
validate the custom kernel.

#### Terminal mechanism smoke

The bounded local-3090 smoke is terminal and rejects this approximation for the
current Qwen3.8 GGUF/runtime pair.  llama.cpp commit
`9731ad3f29da96f588711a0d1eb08cf210721e16` logged:

> KV cache shifting is not supported for this context, disabling KV cache shifting

With an 8,192-token slot, a 7,441-token prompt, `--context-shift`, and
`--keep 2048`, both a finite 1,400-token request and an infinite streaming
request stopped after 750 generated tokens at 8,191 total tokens with
`truncated=1`.  No shift occurred.  The immutable local evidence is under
`eval_out/qwen38_llama_context_shift_smoke_local3090_20260831`.  Do not retry
this shortcut on Qwen3.8 unless llama.cpp gains explicit shifting support for
this hybrid context; the exact Ada kernel port remains the only active lane.

## Correctness tests before model evaluation

For the exact port, compare CUDA output and log-sum-exp against a PyTorch reference
that explicitly concatenates prefix and local-window attention.  Cover:

- batch 1 and 8;
- prompt/prefix lengths `0, 1, block_n-1, block_n, block_n+1`;
- windows `256, 1024, 4096`;
- total lengths immediately below, at, and above the window boundary;
- prefix/local overlap and a large skipped middle interval;
- prefill and decode;
- BF16 and FP16;
- deterministic allclose thresholds plus a sentinel where a prefix-only key must
  change the selected value.

Any compile-only, crash-only, or perplexity-only result is insufficient.

## ARC quality/speed gate

Use a fixed label-safe eight-task executable-induction panel, K=4, identical
sampling seeds, raw and deterministic outer-fence-recovery lanes, and the pinned
host verifier.  Compare full attention to Prefix Sliding at two windows selected
before scoring.  Report:

- fully solved tasks at K=4 and fresh-generator exact tasks;
- demonstration fit and syntax/contract validity;
- generated tokens, wall time, tokens/second, and solves/GPU-hour;
- peak memory and any request retries or truncation;
- exact prefix/window/context settings and source/build hashes.

Promotion requires no loss of solved tasks, no more than a 0.10 absolute drop in
contract validity, at least a 1.35x wall-throughput gain on requests that enter the
sliding regime, and zero protocol violations.  Only then run a fixed 15-task ARC-2
holdout gate.  A result from the llama.cpp approximation does not waive the exact
kernel correctness gate for a vLLM deployment.

## Scheduling

Prefix work is nonblocking.  Verified-teacher distillation continues on the GH200.
The local 3090 first installs the released vLLM 0.28 runtime and validates the
minimal Qwen R-SWA adapter.  A long custom FlashAttention build starts only if the
released Triton R-SWA route fails its correctness or hybrid-Qwen gates.
