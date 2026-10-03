# Executable-only prompt ablation on public-development 15

Paired prompt-policy test on the same 15 public-evaluation development tasks / 25 outputs used by the failed four-sample baseline. Generate four no-thinking Qwen-27B NVFP4 programs per task at temperature 0.8, top-p 0.95, concurrency 15. The only intended treatment changes are an explicit prohibition on comments, docstrings, prose and unfinished analysis; a required executable first token; and a 2,048-token ceiling instead of 4,096. Show all official training pairs. Query outputs remain unavailable during generation and selection and are scored host-side only after all responses are durable.

Primary prompt-mechanism measures are completion tokens, truncation, comment-line fraction, syntax/contract validity, programs passing at least one and all training pairs, and generation wall time. Secondary development outcomes are full-denominator top-1/top-2 output hits and task-macro points. Compare with the existing same-panel four-sample baseline, but do not treat the different seed as a causal matched-response comparison. This panel is development, not untouched confirmation.

Stop after direct program search and verification. Do not add reasoning repair to rescue this arm. Promote only if executable validity or training fit materially improves at lower cost; any score gain needs fresh replication before competition use.
