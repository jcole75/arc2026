# C26 — Make pruned Flash-Next load on Kaggle 4×L4 under stock SGLang 0.5.21 (GPU memory at load), 2026-10-16

Context: the C24 Kaggle canary (notebooks/arc2026-flashnext-sglang-l4-canary-20261016.ipynb; builder
scripts/build_c24_sglang_notebook.py; runtime scripts/c24_sglang_canary.py; pruner scripts/c24_sglang_prune.py) now gets
through offline install, FA2/QSA probe, checkpoint view + physical pruning (C24_PRUNE_LOADED: 384 experts, router sliced on
all 4 ranks), JIT kernel builds, and full weight load (~9–15 min). It then dies with CUDA OOM in SGLang's NVFP4→Marlin MoE
repack (sglang/srt/layers/quantization/marlin_utils_fp4.py `_repack_moe_fp4_weight_for_marlin` → torch.stack, called from
modelopt_quant.py:2681 `prepare_moe_nvfp4_layer_for_marlin`), on both prune12 (21.48 GiB allocated of 22.03) and prune25
(21.14 GiB allocated). Telemetry: GPU0 used jumps 1.36 GiB → 17.4 GiB at model construction for prune25, versus the C23/C23c
budget of ~15.2 GiB payload/rank. Logs from the last run are in /media/jcole75/8T/arc2026-runs/c24-20261016/canary-output/c24/
(server.log, runtime.log, resources.jsonl, launch.json with the exact server argv, budget.json, checkpoint-receipt.json).
The SGLang wheel is in /media/jcole75/8T/arc2026-data/c24-sglang-0-5-21-cu130-py312-sm89/wheels/. Kaggle torch-visible total
per L4 = 23659151360 B (22.03 GiB); host RAM 202.6 GB.

Do (CPU/desk + local experiments only; no Kaggle pushes):
1. Exact per-rank GPU memory accounting for TP4+EP4, language_model_only, MTP0, prune25 (and prune375/prune50 masks; masks:
   configs/flashnext/prune25_arc2_capture_20261016.json and the GH200 copies under
   /lambda/nfs/east-3/arc2026-drm/runs/flashnext_routing_capture_c23b_20261015/masks/ — scp read-only) as SGLang 0.5.21
   actually constructs the model: build the model on the meta device (or with a fake TP/EP group) from the checkpoint view
   config and list every parameter/buffer per rank with bytes. Explain the 17.4 vs 15.2 GiB gap (e.g. unsharded
   embeddings/lm_head, PLE projections, replicated modules, padding, vision/MTP remnants, Marlin workspace).
2. Repack peak and steady state: what the Marlin NVFP4 MoE post-processing adds per layer (bf16 scale conversion, tensor_list +
   stack + original), and whether old storage is freed. Design the smallest fix: e.g. a mounted/monkey-patched
   process_weights_after_loading that repacks expert-by-expert into a preallocated output, frees originals, keeps processed
   scales in their final dtype, and calls torch.cuda.empty_cache() between layers; and/or loader options that avoid the peak.
   Also consider loading options already in SGLang (weight_loader_disable_mmap, startup_weight_load_mode, etc.).
3. Pick the configuration that fits with a useful KV pool: prune25 (preferred; dev40 22/40), else prune375, else prune50
   (GH200 dev40 results for 37.5/50% land ~03:00 CT tonight in runs direct_xhigh_a1_flashnext_prune375_dev40_c23b_20261015 /
   prune50 — report them if available). Give the expected resident 59k streams after the fix.
4. Implement the fix in scripts/c24_sglang_canary.py (+ builder), keep tests green, rebuild the canary notebook with the
   chosen mask, and port the same fix into the C25 submission notebook builder (scripts/build_notebook.py --llm
   flashnext-sglang; notebooks/arc2026-nvarc38-flashnext-sglang-v030-20261016.ipynb), including the other Kaggle fixes
   already made to C24 tonight (see git log for scripts/c24_sglang_canary.py: competitions path, venv --without-pip + pip
   --python, device floor 22000 MiB, venv/caches under /tmp, unversioned CUDA .so symlinks in lib and lib64, longer load cap).
   Copy the push bundle notebook to
   /media/jcole75/8T/arc2026-runs/c24-20261016/kaggle-kernels/arc2026-flashnext-sglang-l4-canary-20261016/ (keep that
   directory's kernel-metadata.json as is). Report docs/experiments/task_c26_20261016.md. Commit. Target ~3 h.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels, upload datasets, or submit; never touch anything named arc3-* or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md; no GPU jobs on the GH200 (its queue is busy) — local CPU only; keep model weights and run outputs out of git; check `df -h /` before large writes and stop if root free space would drop below ~200 GB; never copy Hugging Face or Kaggle tokens to remote machines; if blocked or uncertain about a decision that costs more than ~1 GPU-hour, write the question into the report and stop. Times in US Central.
