# Qwen-27B LOO direct-grid full public120 routing screen

Run the frozen direct-grid prompt and deterministic held-out training-pair rule
on all 120 ARC-AGI-2 public evaluation tasks. The model receives only remaining
training pairs plus the held-out training input. Query test inputs and outputs
are excluded. Score exact and pixel accuracy against the known held-out training
output host-side after generation completes.

Configuration: Qwen3.8-27B NVFP4/vLLM on GH200, thinking disabled, one sample,
temperature 0.7, top-p 0.95, top-k 20, max 4,096 tokens, concurrency 15, seed
20260923. Preserve raw responses, normalized numeric-string JSON grids, prompt
and completion token counts, per-task scores, generation time, and the full
startup-to-cleanup clock. This creates a routing feature; it does not establish
competition-query accuracy or authorize hard rejection of low-score tasks.
