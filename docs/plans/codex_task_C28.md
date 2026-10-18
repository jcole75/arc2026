# C28 — FP8 27B + LoRA adapter serving for the ARC-2 Kaggle notebook (build + L4 speed canary), 2026-10-17 night

Why: the fine-tune path is fixed by serving on FP8. On the GH200 (vLLM 0.30, --enable-lora, MTP-2), the C1f adapter
scored 47 vs the official FP8 base's 43 on the 86 half-panel outputs (BF16: 40 vs 39; NVFP4: 31 vs 44 — bf16 LoRA
deltas do not transfer onto NVFP4). The hint-distilled adapters C1d (r32) and C1e (r16) are being re-tested on FP8 on
the GH200 overnight (queue q55f/q55g). To use any adapter on Kaggle, the submission notebook must serve the FP8 27B with
a LoRA adapter on 4×L4 at a speed comparable to our NVFP4 serving (n16 auto: ~370 tok/s; the 39.31 entry).

Assets (verify, don't assume):
- Public Kaggle dataset `saltb0x/qwen3-8-27b-fp8` = mirror of `Qwen/Qwen3.8-27B-FP8` (25,346,275,232 bytes, includes
  crc32.txt; file sizes match our GH200 download of the official repo at /lambda/nfs/east-3/arc2026-drm/models/Qwen3.8-27B-FP8).
  Verify the file list is complete (layers-0..63, mtp.safetensors, config/index) via the Kaggle API; alternatives with
  the same bytes: `jakobbrggen/qwen3-8-27b-fp8-hf-snapshot`, `mustangliu/qwen38-27b-fp8-hf-snapshot`.
- Adapter dataset `jcole75/arc2-c1f-r16-adapter` (uploading now: adapter_model.safetensors + adapter_config.json, r16;
  base_model_name_or_path in the config points at a local BF16 path — vLLM ignores it, but check our loader doesn't).
- Our vLLM 0.30 wheelhouse `jcole75/vllm0300-cu130-py312-wheelhouse` and the NVARC assets as in every current entry.
- GH200 job that served FP8 + LoRA successfully: /home/ubuntu/arc2026-staged/memhole/scripts/c1f_fp8_halfpanel_gh200_20261017.sh
  (vLLM flags: --max-model-len 262144 --enable-lora --max-lora-rank 16 --lora-modules c1f=<dir>, MTP-2, no explicit
  --quantization; the checkpoint's quantization_config is fp8 e4m3 block).

Do:
1. Add `--llm fp8-lora` (or equivalent options) to scripts/build_notebook.py: model_dataset = the FP8 mirror, server args
   without `--quantization compressed-tensors` (fp8 auto-detected; confirm vLLM 0.30 picks the FP8 Marlin/CUTLASS path on
   SM89 — Ada has FP8 tensor cores), `--enable-lora --max-lora-rank <r> --lora-modules arc=<adapter mount>`, the client's
   served model name set to the adapter so every 27B request uses it, `--adapter-dataset` and `--adapter-rank` options,
   MTP-2 kept (confirm LoRA + MTP spec decode works in 0.30; the GH200 run did). Everything else identical to the 39.31
   notebook (n16, auto KV, host tier 32 GB, smallest-first, chain, follow-up, slot priority, NVARC settings as given).
   The fallback submission must still be written before any model starts; the 8 inline acceptance checks must still run.
2. Build two notebooks: (a) a **speed canary** that skips NVARC (--no-nvarc style) and runs the direct harness on the
   visible placeholder tasks for ~60 min at n16 logging tok/s, preemptions, KV pool, and LoRA load receipts
   (notebooks/arc2026-fp8-lora-l4-speed-canary-20261018.ipynb, never submits); (b) the **submission candidate**
   notebooks/arc2026-n16-fp8-c1f-nvarclong-nvslot2-v030-20261018.ipynb with the 10-19 NVARC settings
   (--nvarc-seconds-per-key 1800 --nvarc-inference-permute 2 --nvarc-rescore-permute 2 --nvarc-dfs-timeout 1080). Kernel
   metadata for both (private, NvidiaL4, no internet, docker image
   gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461, title = slug)
   under kernels/<name>/push/. Do not push.
3. Tests for the builder path; report docs/experiments/task_c28_20261018.md (what changed vs the 39.31 notebook, the exact
   server command, dataset verification, the go rule: canary ≥ ~330 tok/s sustained at n16 with 0 errors and LoRA
   receipts present → submit the candidate). Commit as you go. Target ~3 h.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels, upload datasets, or submit; never touch anything named arc3-* or ARC-3's GH200 reservation lines; no GPU jobs on the GH200 (its queue is busy; reading its run outputs over ssh ubuntu@192.222.56.189 is fine); keep model weights and run outputs out of git; never copy Hugging Face or Kaggle tokens to remote machines; if blocked, write the question into the report and stop. Times in US Central.
