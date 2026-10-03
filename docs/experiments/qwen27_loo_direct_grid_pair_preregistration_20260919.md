# Qwen-27B LOO direct-grid routing screen

**Frozen before generation:** 2026-09-19 11:45 America/Chicago.

The direct-code and two no-thinking code-repair screens failed to pass any
visible training pair. This pair tests whether code syntax and execution hid a
cheaper model-competence signal.

- Development calibration: the existing public30 LOO panel.
- Task-disjoint confirmation: the existing dev16 LOO panel.
- Model/runtime: Qwen3.8-27B NVFP4 in the pinned GH200 vLLM image.
- One response per task, thinking disabled, temperature 0.7, top-p 0.95,
  top-k 20, 4,096-token cap, concurrency 15.
- Input: all remaining visible training pairs and one held-out training input.
- Output: only the predicted held-out training grid as JSON.
- Labels remain host-side and are opened only after generation is durable.

Report parse rate, shape-match rate, exact held-out passes, mean/quantiles of
held-out pixel accuracy, completion tokens, and startup-to-cleanup charged
time. On public30, compare exact and continuous pixel accuracy with historical
OpenCode task solves. Freeze one cutoff from public30, then report the same
gate without retuning on dev16. Reject routing if task-disjoint discrimination
is absent or if false negatives exclude too many OpenCode-solvable tasks.

