# Standalone CodeT5-large engine

The engine in `codet5_engine.py` is the compact CodeT5 component embedded by
the DRM ensemble notebook.  It accepts only the challenge mapping (training
input/output pairs and test inputs) and never reads a solutions file.  It
implements the legacy ARC prompt, leave-one-out test-time training, the eight
reversible D4 geometric views with a deterministic random color permutation,
BF16 CUDA full-weight fine-tuning, focal token loss (effective gamma 2.0,
alpha .2, EOS weight 1.2), and deterministic two-beam inference.  Candidates
are decoded back through the inverse view and grouped
by original task/query using vote count and beam score.

The source repository's default augmentation manager also declares optional
mixup, cutmix, inset, combine, color-gradient, and input/output-swap modes.
The frozen native runner does not select those modes for this workload: its
TTT path calls `get_n_augs_flexible(..., n=1, "ttt", ...)`, and the weighted
allocator gives that one slot to `geometric_color`; its AIRV path enables only
`geometric_color`.  The standalone implementation therefore omits dormant
cross-task modes while preserving the augmentation actually selected by the
frozen run.  The frozen native settings retained here are
group size 30, 11,250 TTT items, 3,000 AIRV items, microbatch 1, gradient
accumulation 16, one epoch, AdamW at 2e-5 with weight decay .03, input/target
limits 2,100/1,000, train tokenizer dropout .2, inference tokenizer dropout
.1, deterministic label tokenization, BF16, inference batch 8, and two beams.

`run_codet5` treats `deadline` as an absolute `time.monotonic()` value.  It
writes only `candidates.json` (atomically after each inference view) and small
metadata; no intermediate model checkpoints are written.  CUDA absence is a
hard error so a notebook cannot silently claim a CPU fallback.  The expected
`/kaggle/input/codet5-large` checkpoint has
`tie_word_embeddings=false` and distinct saved `shared.weight` and
`lm_head.weight` tensors.  The loader requires that untied config before
construction, sets it explicitly, repairs only encoder/decoder input tables to
point at `shared.weight`, and checks both pointer identity and tensor equality
for the output head after loading.  It fails closed for a tied or copied head,
so a different checkpoint cannot silently change the recipe across
Transformers versions.

The native augmentation config also marks mixup, cutmix, inset,
input/output-swap, combine, and mixup-combine as TTT-capable.  In the frozen
runner each TTT call requests exactly one augmentation; the native weighted
allocator assigns that single slot to `geometric_color` (the largest
fractional share), while AIRV enables only `geometric_color` for inference.
The support pool remains prompt-only challenge data either way.

An independent CPU check of the native `get_n_augs_flexible` call with
`n=1` returned `by_type.geometric_color.requested=1` for both `ttt` and
`inference`, which is the allocation evidence used for this compact port.
The native combined augmenter samples its geometric pair randomly; this port
uses a seeded index modulo eight so all eight D4 elements are covered and the
decoder is deterministic.  This changes the random view schedule but not the
transform set or inverse semantics.
The eight encoder functions and inverse decoders were compared directly on an
asymmetric rectangular grid: all 8/8 forward transforms and 8/8 inverses match
the native functions exactly.

The bundled model has `tokenizer.json` but no `spiece.model`; the loader falls
back from the slow T5 AutoTokenizer selection to the serialized fast BPE
backend and sets its backend dropout for the train (.2) and AIRV (.1) tokenizers.
The label tokenizer is loaded separately and remains deterministic.

Checkpoint provenance is explicit.  The Kaggle notebook uses the verified
remote CodeT5-large artifact with SHA-256
`57a2a353e9f2e2262cdcbe8beac190d88db8f2455bcb37fc3da14986d4c6c0e5`.
The local crashed-run artifact had SHA-256
`c2b6a121f45589a9fd20d618c192cd7253be1ab686139540fb8ed90e2bc7f6ce` and is
a different file; it must not be substituted silently.
The notebook records the selected path and hash before loading.

The compact port was checked against the native implementation at these
boundaries: `src/modules/dataset_generator.py` for the one-view TTT/AIRV
calls, `src/modules/augmentation_framework.py` for weighted allocation,
`src/modules/losses.py` for focal loss and EOS weighting, and
`src/modules/training_worker.py` for untied embedding repair.  CPU tests cover
exact prompt/target text, all eight distinct reversible D4 views, strict grid
parsing, partial gradient accumulation, and a tiny generation loop.

The reference audit also runs an actual fixed-weight CPU
`T5ForConditionalGeneration`: standalone and native focal loss both produce
`4.710846424102783`, with absolute scalar difference `0.0` and maximum shared
embedding gradient difference `0.0` on the fixed token batch.  A separate tiny
T5 generation smoke returned two beam groups for two prompts, confirming the
batched output grouping.

The worker writes an empty candidate file before loading, then atomically
updates metadata at pre-TTT and post-TTT phases with generated/retained filter
counts, planned optimizer steps, elapsed time, and CUDA allocator counters.
It rejects zero retained TTT items and raises on non-finite loss or gradient
norm, rather than proceeding to untrained or corrupted inference.  AIRV logs
progress at the configured logging interval and candidates remain durable after
each inference batch.  The default batch is eight, matching the frozen
`eval_batch_size=8` setting; no OOM retry silently reduces it.

Kaggle version 1 exposed a Transformers 5 migration: T5Config rewrites
`tie_word_embeddings` to true after using the serialized value for output
scaling. The loader now validates the raw config explicitly, restores false
before model construction, and disables decoder-output scaling for this
untied checkpoint. A real CPU .bin reload test verifies exact preservation
of separate shared/head weights and forward logits. Raw tied or unspecified
checkpoint configs remain rejected. The on-device head checks still run.
