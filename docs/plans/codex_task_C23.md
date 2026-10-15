# C23 — Flash-Next on 4×L4 without CPU offload: pruned accuracy + Kaggle-ready speed canary (2026-10-15)

Why: on the full eval120 (GH200, same direct harness, xhigh, 100k cap, 1 attempt, chain-tests) Flash-Next NVFP4
solved **83/172** vs the 27B's **64/172** (same scorer), 10.13M vs 9.29M completion tokens. Per attempt it is ~1.3×
the 27B. On 4×L4 the unpruned model ran 66–120 tok/s with 4–6 GiB/GPU CPU offload and BF16 KV (C19/C19c), ~4× too
slow: the hidden set is ~340 outputs × ~59k tokens ≈ 20M tokens, i.e. ≥ ~450 tok/s sustained over ~12 h, and the 27B
does ~360–490 tok/s on Kaggle L4. Flash-Next is only worth porting if a no-offload L4 config reaches roughly the 27B's
throughput without losing the accuracy edge. C23 answers both questions as cheaply as possible.

Read first: docs/experiments/task_c15_20261013.md (Csaky stack: RadixArk NVFP4 base, ARC-GPTQ expert overlay,
prune12.json 64/512 experts per layer, MTP0, INT4 KV patches that reject SM89), docs/experiments/task_c19_20261014.md
(vLLM 0.30 on SM89: Marlin W4A16 experts, QSA requires BF16 main KV, native EngramConfig cpu_offload for PLE, measured
tok/s), docs/experiments/flash_next_l4_serving_notes_20261014.md, docs/experiments/flash_next_reassessment_20261011.md,
and the q33 GH200 job (ssh ubuntu@192.222.56.189:/home/ubuntu/arc2026-staged/memhole/gh200_queue/done/q33_flashnext_eval120.sh)
for the GH200 serve recipe that produced 83/172.

Do:
1. **Memory/speed plan (desk, ~1 h).** Exact per-GPU budget on a 22.5 GiB L4 for TP4 (and TP2×PP2 / EP variants if
   vLLM 0.30 supports them for this model) with: experts NVFP4 via Marlin at 0%, 12.5% (Csaky prune12) and 25% pruning;
   vision tower dropped; MTP dropped vs kept; PLE FP8 in host memory (native EngramConfig cpu_offload); BF16 main KV
   (QSA constraint) + GDN state + indexer cache. Give the stream count × average context that fits with zero weight
   offload, and the arithmetic decode ceiling. State which config to test first.
2. **Pruned accuracy on GH200 (the go/no-go for accuracy).** Implement expert pruning for the q33 serve recipe as a
   mounted patch (router rows/logits for dropped experts removed or set to −inf; physical removal not needed on GH200).
   Use Csaky's prune12.json (fetch only that small file; never copy tokens to the GH200), and if cheap, derive an
   ARC-2-specific ranking from router statistics captured on ARC-2 *training* prompts (never eval120/dev40 labels) for a
   25% mask. Write the job as /home/ubuntu/arc2026-staged/memhole/gh200_queue/queue/q33b_flashnext_pruned_dev40.sh
   (copy q33's structure: schedule START/FINISH lines, flock, latest-line ARC-3 claim check — the job must stop when the
   *latest* ARC-3 line is "ARC-3: CLAIMS GPU", and a later "GPU free"/"RELEASE"/"NO CLAIM" line releases it). Dev40 file:
   /home/ubuntu/arc2026-staged/direct_gh200_20261002/dev40_targets_20261013.json. Reference: unpruned Flash-Next 23/40
   and 21/40 (two seeds), 27B 20/40. Do not run it yourself; the standing runner executes queue/*.sh in name order.
   Smoke-test the patch only if the GPU is free (no live ARC-3 claim) and for < 15 min.
3. **Kaggle L4 speed canary notebook (build only, do not push).** Self-contained notebook (all code inline; datasets
   only for weights/wheels) using our vLLM 0.30 offline wheelhouse dataset (see scripts/build_notebook.py and the v030
   notebooks for the dataset slugs) and the public Kaggle attachments C15 identified (keithtyser RadixArk NVFP4 model,
   richardcsaky ARC-GPTQ overlay + prune mask). Config from step 1, no CPU weight offload. It serves Flash-Next, runs
   dev-style prompts from the visible placeholder tasks (training tasks; no labels needed) at 8 and 16 streams for
   ~25 min each, logs aggregate and 5-minute tok/s, preemptions and KV usage, and writes a valid placeholder
   submission.json. Total runtime ≤ 75 min including load. Save as notebooks/arc2026-flashnext-l4-speed-canary-20261015.ipynb
   with kernel-metadata ready; I will push it.
4. Report docs/experiments/task_c23_20261015.md: the memory table, the chosen config, the patch, the queue job path,
   the notebook path, and the decision rule: port only if pruned accuracy ≥ 22/40 on dev40 AND the L4 canary sustains
   ≥ 350 tok/s at depth. Commit as you go. Target ~4 h.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels or submit; never touch anything named arc3-* (containers, kernels, dirs) or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md on the GH200 (ssh ubuntu@192.222.56.189); any GPU job on the GH200 must append a START/FINISH line to that schedule file, take flock /home/ubuntu/gh200_gpu.lock, and stop within 5 minutes if the latest ARC-3 line in that file is "ARC-3: CLAIMS GPU"; keep model weights and run outputs out of git (use /lambda/nfs/east-3/arc2026-drm/runs on the GH200 and /media/jcole75/8T/arc2026-runs locally); never copy Hugging Face or Kaggle tokens to remote machines; if blocked or uncertain about a decision that costs more than ~1 GPU-hour, write the question into the report and stop. Times in US Central.
