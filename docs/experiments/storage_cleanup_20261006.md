# Lambda storage cleanup (2026-10-06/07, user-approved)

With the ARC-2 path settled (stock Qwen3.8-27B NVFP4 direct prompting + NVARC fast pass), the user approved removing
closed experiments from the Lambda NFS (`/lambda/nfs/east-3`) and a few GH200 local folders.

- **Removed:** 949 paths, 1,724 GB by the pre-deletion manifest
  (`storage_cleanup_manifest_20261006.tsv`: size in MB and path for each).
  - DRM runs, data and models; T5/CodeT5/LongT5; T5Gemma longmix.
  - RLVR and fresh-RL runs; 27B fine-tune runs (GRPO, SFT, DPO, numericchars); FastMTP run and hidden states.
  - Closed 27B variants (W4A16/INT4/AutoRound, splices, ThinkingCap, swift, RLVR-merged, numericchars).
  - Other base models (Qwen3.6-35B-A3B, Qwen3-Coder-30B, Qwen3.5-9B/4B, LLaDA-8B, Spark-X2.5-4B, Qwen3.5-27B).
  - NVARC Qwen training data and `hf_cache`; FP8/GGUF copies of the 27B.
  - OpenCode/ARCsmith runs except the three 27B holdout30 runs; speculators env.
  - Local: the old Qwen3.8 GGUF, the DFlash2 drafter, and `arc2026/eval_out`.
- Five root-owned (docker-created) model folders needed `sudo rm`; afterwards no manifest path remained.
- **NFS usage:** 1.8 TB → **105 GB**.
- **Kept:**
  - NVFP4 27B (served) and BF16 27B.
  - All `runs/direct_*` (holdout30 and eval90).
  - On-policy traces (`rft_traces_*`, eval90 traces).
  - `poe_select_*`, `nvarc_ttt_r11` (holdout30 results), the three `arcsmith_q27_*` runs.
  - `data/nemotron-sft-arc-agi-v1`, the selector venv (`qwen35_27b_train/venv`), `arc2026-staged` scripts.
- **Not touched:** ARC-3 session paths; `/home/ubuntu/models/dots3-note-prev-iq2xs-b5e996be` (79 GB, owner unclear).
