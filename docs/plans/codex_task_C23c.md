# C23c — Can stock SGLang serve Flash-Next on 4×L4 with FP8 KV (+MTP)? Desk/source study, 2026-10-15

Context: C23 (docs/experiments/task_c23_20261015.md) shows vLLM 0.30 on 4×L4 leaves 1.84 GiB/rank cache at 12.5% expert
pruning and 3.84 GiB at 25%, because vLLM's native QSA rejects every main-KV dtype except BF16. ARC-3 serves Flash-Next on
Kaggle (RTX PRO 6000, SM120) with SGLang (their Pennyroyal fork) using **FP8 e4m3 KV**, MTP 3 steps with the albucino int4
drafter and FR-Spec 64k draft vocab (docs/experiments/flash_next_l4_serving_notes_20261014.md; example launcher CFG cell in
/home/jcole75/arc3-local-runs/franzen-fork-20261001/next/expbreak-dprime-demo/candidate/*.ipynb — read-only). FP8 KV would
roughly halve the growing cache (12 KiB → ~6 KiB/token/rank) and double resident streams. C21 installed stock SGLang 0.5.21
on L4 for the 27B (docs/experiments/task_c21_20261014.md). C23b (another Codex run, in progress) owns
task_c23_20261015.md and the GH200 queue; do not edit those.

Do (source/desk only — no GPU, no downloads of weights, no cloud, no Kaggle push):
1. Does **stock SGLang 0.5.21** (or the latest stock release) include a model implementation for Qwen3.8-Flash-Next
   (qwen4_exp / GDN + QSA + PLE + hyperconnections)? If not, which SGLang build does ARC-3 use (version/commit from their
   notebook or datasets) and is its Flash-Next support SM120-specific? Inspect source only.
2. For that implementation on **SM89**: which attention/QSA, GDN, MoE (W4A16 Marlin / NVFP4 fallback) kernels are used;
   is FP8 e4m3 KV supported for QSA there; is MTP/EAGLE with the albucino int4 drafter supported; how is PLE handled
   (host memory?); is expert pruning/loading of a masked checkpoint feasible (or would we need a pruned checkpoint copy).
3. Memory budget rows (reuse scripts/c23_flashnext_budget.py logic in a new script or a new function, don't break C23's):
   FP8 KV at 12.5/25/37.5/50% pruning, MTP0 vs MTP3 (drafter memory), TP4: cache GiB/rank and resident 59k contexts.
4. Verdict: is "SGLang + FP8 KV (+MTP3) + 25% pruning" a credible ≥10-resident-stream, ≥350 tok/s config on 4×L4, what
   would a Kaggle canary need (wheels, attachments), and the effort estimate. Report docs/experiments/task_c23c_20261015.md.
   Commit. Target ~1.5 h.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels or submit; never touch anything named arc3-* (containers, kernels, dirs) or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md on the GH200 (ssh ubuntu@192.222.56.189) — reading ARC-3's local notebooks under /home/jcole75/arc3-local-runs is allowed, never modify them; no GPU jobs in this task; keep model weights and run outputs out of git; never copy Hugging Face or Kaggle tokens to remote machines; if blocked or uncertain about a decision that costs more than ~1 GPU-hour, write the question into the report and stop. Times in US Central.
