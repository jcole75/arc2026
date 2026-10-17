# C27 — Flash-Next MTP-3 (speculative decoding) variant of the C24 Kaggle L4 speed canary, 2026-10-17

User approved one MTP test (10-17 ~06:00 CT). Context: the C24 canary finally works end to end on Kaggle 4×L4
(notebooks/arc2026-flashnext-sglang-l4-canary-20261016.ipynb; scripts/c24_sglang_canary.py; builder
scripts/build_c24_sglang_notebook.py; pruner scripts/c24_sglang_prune.py; latest outputs and logs in
/media/jcole75/8T/arc2026-runs/c24-20261016/canary-output/c24/, summary.json there). Measured with prune25
(configs/flashnext/prune25_arc2_capture_20261016.json, sha 036eb8cf…), MTP0, FP8 KV, mem-fraction 0.90 (582,016-token
pool/rank), decode CUDA graphs only: 4 resident → 131 tok/s (32.8/stream); 8 offered → 6 resident (KV-bound at ~80k
context) → 163 tok/s. The 27B does ~360–490 tok/s on the same L4s; Flash-Next needs ≳300 tok/s sustained to be worth
submitting. Speculative decoding is the last lever. Read the git log of scripts/c24_sglang_canary.py for every Kaggle
fix made 10-16/10-17 (competitions path, venv --without-pip, /tmp env, CUDA .so links in lib+lib64, libcuda.so +
LIBRARY_PATH, Marlin repack memory fix, mem 0.90, --disable-prefill-cuda-graph, prefetch, tolerant metrics) — keep all.

Do:
1. Add an MTP option to the canary (builder flag, default off so the MTP0 notebook is unchanged): SGLang 0.5.21 stock
   speculative decoding with 3 steps, topk 1, 4 draft tokens (NEXTN/EAGLE path per docs/experiments/task_c23c_20261015.md
   sections on MTP), TP4 for the drafter, **no FR-Spec token map** (stock TP4 FR-Spec bug, C23c). Drafter choice:
   (a) the public Kaggle model `dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1` that ARC-3 uses
   (mtp-dense BF16 + routed experts INT4 g32; see docs/experiments/flash_next_kaggle_inputs_arc3_20261016.md) — check its
   file layout/config via the Kaggle API metadata (read-only, small files only) and whether stock SGLang loads it on SM89;
   or (b) the native BF16 MTP layer inside the attached RadixArk checkpoint (C24's checkpoint view currently drops MTP).
   Pick the one stock SGLang can load with least code; justify in the report. Prune only the target, not the drafter.
2. Memory: recompute the per-rank budget with the drafter (weights + its KV/state + verify buffers) at mem-fraction 0.90
   (adjust if needed to keep ≥1.5 GB headroom after the pool) and set admission accordingly; arms: offered 4 and 6,
   20 min each; log accept length / acceptance rate from SGLang metrics or logs, plus per-stream and aggregate tok/s.
3. Build notebooks/arc2026-flashnext-sglang-mtp-l4-canary-20261017.ipynb + a push bundle dir
   /media/jcole75/8T/arc2026-runs/c27-20261017/kaggle-kernels/arc2026-flashnext-sglang-mtp-l4-canary-20261017/ with
   kernel-metadata.json (id/title = jcole75/arc2026-flashnext-sglang-mtp-l4-canary-20261017, private, NvidiaL4, no
   internet, docker_image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461,
   dataset jcole75/c24-sglang-0-5-21-cu130-py312-sm89, model keithtyser/qwen3-8-flash-next-nvfp4/PyTorch/radixark-modelopt-fp4/1
   plus the drafter model source if used, competition arc-prize-2026-arc-agi-2). Tests green. Report
   docs/experiments/task_c27_20261017.md. Commit. Target ≤ 2 h. I push it.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; never spend money; never push Kaggle kernels, upload datasets, or submit; never touch anything named arc3-* or ARC-3's GH200 reservation lines; no GPU jobs; keep model weights and run outputs out of git; never copy Hugging Face or Kaggle tokens to remote machines; if blocked, write the question into the report and stop. Times in US Central.
