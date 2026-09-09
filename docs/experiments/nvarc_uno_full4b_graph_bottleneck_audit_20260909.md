# NVARC Uno full-4B graph bottleneck audit — 2026-09-09

This is a read-only CPU audit. It inspected the frozen source tree at
`/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/source`,
the archived teacher/proposal graph probes, and the recorded synthetic grid
timings. No GPU process was started and no source, adapter, or active run was
changed.

The archived component probes are clean on output correctness: all six
teacher-versus-teacher+proposal variants reached EOS with exactly 598 tokens.
The eager width-1/width-4 generation ratio was **1.2177389759x**. With CUDA
graphs, the same ratio fell to **1.0236481969x**. The graph probe reports no
misses in its graph gate; this is therefore not a graph-fallback problem. The
current c6 live observation is consistent with that diagnosis: width 1 was
13.79 s, width 2 was 15.50 s, and width 4 was 1.154729x faster than the AR
control, with 2,928 graph hits and zero misses. Those live values are parent
observer evidence, separate from the archived six-variant probe.

The frozen model is unquantized BF16 Qwen3-4B (`hidden_size=2560`,
`intermediate_size=9728`, 36 layers). The teacher adapter is rank 64 with
seven target projections per layer, RS-LoRA scale 8, and 504 exported tensors
(252 A/B slices). The proposal is rank 8 on the same seven targets. The full
teacher equivalence receipt confirms runtime storage is BF16 and all 252
slices load, while its separate prefill-cast check is marked failed at the
existing 0.05 logit tolerance; its token sequence check still passes. The
runtime therefore must be compared against the current BF16 adapter path,
not an assumed merged FP32 reference.

The specific avoidable bottleneck is in
`nano_vllm_uno/layers/linear.py`:

* `_apply_teacher_lora` at lines 301–313 runs a rank-64 A projection and B
  accumulation for every teacher slice on every row.
* `_linear_with_lora` at lines 321–328 then calls `_apply_lora` synchronously
  when proposal slices are present. This teacher branch bypasses the existing
  proposal A-projection overlap path at lines 334–356, even though
  `load_lora_adapter` has already created the proposal overlap stream in
  `nano_vllm_uno/utils/lora.py:202-217`.
* Proposal slices are packed for each module at
  `nano_vllm_uno/utils/lora.py:191-200`, but teacher slices are not packed or
  overlapped. The comments at `linear.py:326-328` explicitly call this a
  bounded prototype and defer overlap.

This matters most for the speculative width-4 draft. Width 1 never enables
the proposal mask; width 4 executes the teacher contribution and then the
proposal contribution on the same main stream. CUDA graphs remove Python and
launch replay overhead, but they faithfully capture those extra sequential
adapter kernels. That explains why graph replay makes width 1 much faster but
does not preserve the eager proposal ratio.

The smallest legitimate optimization is a **teacher-aware proposal overlap**
in a future matched source snapshot. When teacher and proposal adapters are
both installed, TP is 1, the input is CUDA, and the proposal mask is enabled:

1. launch the already-existing proposal A projection on the overlap stream;
2. run the base projection and teacher A/B update on the main stream;
3. wait for the proposal A result; and
4. apply the proposal B slices to the completed output.

The proposal hidden result depends only on the input and mask, while the
teacher update depends on the same input and is independent of that result,
so this preserves the arithmetic and the BF16 rounding order of each adapter
path. It also preserves dynamic per-task TTT: `refresh_teacher_lora_slice`
continues to update the existing fixed-shape teacher buffers in place, with no
graph recapture. CUDA graph capture already records stream waits in the model
forward; the change should be validated rather than assumed to work under
capture.

A teacher merge could remove more kernel work, but it is a second experiment,
not the first fix. The base is BF16 and the teacher is exported FP32 then cast
to BF16 at runtime. Replacing the two runtime projections with a BF16
`B @ A` update can change logits through a different rounding/order of
operations. It also requires retaining an immutable base-weight copy and
reapplying a new merge after each task's TTT refresh. The existing correctness
gate deliberately uses additive hooks without a merge for this reason
(`scripts/run_nvarc_uno_tiny_gpu_correctness_gate_20260909.py:376-403`).
Any merge experiment must prove token equality against the current runtime
teacher path before it is considered a speed optimization.

Rank projection batching is less attractive as the first change. Each of the
seven targets has different input/output dimensions, and there is only one
teacher slice per target module, so the current code has no same-shape teacher
slice group to pack. A cross-module fused kernel would be a larger rewrite.

The bounded validation for the overlap change should use the existing tiny
correctness fixture and no ARC query outputs:

* compare base, teacher-only, proposal-only, and mixed-mask logits and greedy
  EOS sequences against the current implementation; retain the existing BF16
  logit tolerance and require exact token sequences;
* capture only c1 block lengths 1, 2, and 4 with the same teacher/proposal
  adapters, then require all replays to hit their intended graphs and produce
  the same 598-token output;
* measure two warm generations followed by three repetitions with decode timing
  enabled, reporting wall, model-GPU, and exposed non-model time separately;
  accept the change only if width-4 wall time improves without changing output.

The source manifest identifies the only modified runtime files as
`config.py`, `model_runner.py`, `layers/linear.py`, and `utils/lora.py`; the
current audit points specifically to the latter two. This recommendation is
future-only and does not alter the frozen source or the reserved run.
