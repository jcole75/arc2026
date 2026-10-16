# C25 — Submission notebook: NVARC (38.61 settings) + pruned Flash-Next on stock SGLang, 4×L4 (2026-10-16)

User request (10-16): build a Kaggle submission that uses pruned Flash-Next as the LLM solver, with the NVARC part on the
**same settings as our best-scoring submission (38.61)**. The 38.61 entry was the rerun of
notebooks/arc2026-nvarc-orig4b-direct-first-fp32ssm-v030-20261006.ipynb (NVARC MAX_SECONDS_PER_KEY = 1200,
TRAIN_AUG_PERMUTE_N = 4, everything else in its NVARC cells). Tonight's entry
notebooks/arc2026-n24-fp8-triton-nvarclong-nvslot2-v030-20261015.ipynb already carries NVARC cells identical to it (verify
by diff; keep them byte-identical).

Evidence: Flash-Next solved 83 and 76 of 172 eval120 outputs vs the 27B's 64 and 63 (same harness, ~same tokens per
output). 12.5% pruning (Csaky prune12) on dev40: 25 and 17 vs unpruned 23 and 21 (noise). C24 built a stock-SGLang
0.5.21 L4 speed canary (docs/experiments/task_c24_20261016.md, notebooks/arc2026-flashnext-sglang-l4-canary-20261016.ipynb;
wheelhouse dataset jcole75/c24-sglang-0-5-21-cu130-py312-sm89; RadixArk NVFP4 weights via
keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1; prune12 physical, FP8 KV, MTP0, host FP8 PLE,
admission 4). That canary runs on Kaggle tonight at 19:05 CT; its measured tok/s and stable stream count will set the final
serving numbers, so make them SETTINGS values, not code.

Do:
1. Add a solver option to scripts/build_notebook.py (e.g. `--llm flashnext-sglang`), default unchanged, that produces a
   self-contained notebook (all code inline; datasets only for weights/wheels) where:
   - NVARC runs first, exactly as in the 38.61 notebook (cells byte-identical; same time caps), and fully releases the
     GPUs before the LLM server starts (assert free memory on all 4 GPUs).
   - The LLM server is stock SGLang 0.5.21 serving pruned Flash-Next with C24's proven launch code (FA2 path, prune12
     load-time pruning, FP8 KV, MTP0, host PLE, vision off), installed so it cannot break NVARC's environment (separate
     venv/target dir; verify NVARC's torch/unsloth stack is untouched or already finished).
   - The client is our existing direct harness (scripts/direct_arm.py path in the notebook): ARC Prize prompt, xhigh,
     102400 first-turn cap, chain-tests, one attempt + the second-guess follow-up, smallest-first task order, Flash-Next's
     own sampling defaults (as in the GH200 q33 run: check its direct_arm flags), reasoning parser qwen3.
   - Slot priority unchanged: [LLM first answer, NVARC top, LLM follow-up, NVARC second]; complete fallback written
     before any model starts; hidden clock/launch reserves as in our current notebooks; server watchdog: if the SGLang
     server dies or stops producing tokens for N minutes, restart it once and resume unanswered outputs (log it).
   - SETTINGS: llm_streams (default 4), prune_mask (prune12 embedded), max_context, batched tokens, kv dtype — so I can
     retune from the canary without code changes.
2. Build notebooks/arc2026-nvarc38-flashnext-sglang-v030-20261016.ipynb (+ kernel-metadata: private, NvidiaL4, no
   internet, our pinned docker_image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461,
   title equal to the slug, all NVARC sources from the 38.61 kernel metadata plus the c24 wheelhouse and the keithtyser
   model). The visible/canary run must pass our usual 8 inline acceptance checks (INLINE_ACCEPTANCE.json) with Flash-Next
   in place of the 27B, within the public clock.
3. CPU tests for the builder path; report docs/experiments/task_c25_20261016.md (diffs vs the 38.61 and tonight's
   notebooks, settings, memory/time plan: NVARC ~5 h then Flash-Next for the rest, expected outputs reached at the canary's
   measured rate — leave a placeholder for the rate). Commit as you go. Target ~4 h. Do not push or submit.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels, upload datasets, or submit; never touch anything named arc3-* (containers, kernels, dirs, datasets) or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md; no GPU jobs in this task (the GH200 queue is busy); keep model weights and run outputs out of git; check `df -h /` before large writes and stop if root free space would drop below ~200 GB; never copy Hugging Face or Kaggle tokens to remote machines; if blocked or uncertain about a decision that costs more than ~1 GPU-hour, write the question into the report and stop. Times in US Central.
