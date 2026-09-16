# NVARC93K + NVFP4 OpenCode residual Kaggle submission — 2026-09-14

Competition submission **56242750** uses private kernel
`jcole75/nvarc93k-plus-nvfp4-opencode-residual-20260914`, exact version **4**.
Kaggle accepted it at `2026-09-15 01:53:13.097000` UTC with status `PENDING`.
The submitted notebook SHA-256 is
`92965e78820e0b333f08917fd13ba3825acd8fe1b9ede6637f0936870e6db9ae`.

The primary is the canonical scored-equivalent NVARC93K configuration from
submission ref 55728713. OpenCode is the Qwen3.8-27B NVFP4/vLLM TP4, c16,
65,536-context, single-code RLM configuration behind standalone Kaggle score
9.58 (submission 56135363). OpenCode receives only tasks with explicit holes
in the NVARC slot report. It starts from the full NVARC checkpoint, preserves
every valid NVARC attempt, continuously admits hole tasks, and shares the
12-hour startup-through-cleanup clock. A final retained-slot check restores the
primary checkpoint if a filler output changes any protected NVARC slot.

Version 4's visible run passed: remote cell sources matched the local artifact;
metadata was four L4s, private, offline, and pinned to Docker digest
`37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461`;
the structural submission covered all 120 evaluation tasks; the visible runner
returned zero; and the notebook logged its final completion marker without a
Papermill error. The visible run deliberately skips both GPU solvers and does
not establish hidden rerun coverage or score.

Preflight history is retained because it found real deployment issues. Version
1 failed on Kaggle's alternate visible competition mount. Version 2 resolved
that mount only in the notebook process, while the child structural runner
still used the old path; its adapted filler also referenced an absent mode
variable. Version 3 tried to persist the path by modifying `settings.py`, and
the canonical NVARC hash gate correctly rejected it. Version 4 preserves the
pinned settings bytes, resolves both mount layouts in the notebook, and changes
only the visible quota-saving child runner's path.

Receipts and pulled outputs are under
`eval_out/kaggle_nvarc93k_nvfp4_residual_submission_20260914/`. The hidden
competition rerun is pending; its eventual public score and runtime must remain
separate from the successful visible structural preflight.
