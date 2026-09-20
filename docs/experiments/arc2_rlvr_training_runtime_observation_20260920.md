# RLVR training-runtime observation — 2026-09-20

During the r15 one-update smoke, the pinned LEGO-RL environment emitted the
Transformers warning that the Qwen3.5 fast path was unavailable and that it was
falling back to the PyTorch implementation.  Direct inspection established:

- the model is `Qwen3_5ForConditionalGeneration`;
- its text stack has 64 layers, of which 48 are `linear_attention` and 16 are
  `full_attention`;
- the pinned environment does not contain `fla`/`flash-linear-attention`,
  `causal_conv1d`, or `flash_attn`;
- the live r15 process remained healthy and compute-bound, reaching 100% GPU
  utilization at about 83.7 GB allocated while replaying 42,917 generated
  tokens.

This is a credible training-throughput opportunity, not evidence that the
libraries are compatible or faster in this environment.  Do not modify the
running r15 environment.  After r15 produces a valid result, clone or version
the environment, install compatible fast-path packages there, and run a
matched single-update benchmark on an immutable policy-bound group.  Require
matching finite loss/gradient behavior, adapter movement, acceptable backend
audit, and materially lower update wall time before adopting it for a later
campaign.  Preserve the original environment as the reproducibility control.
