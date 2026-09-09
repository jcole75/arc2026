# Uno local 3090 runtime recovery — 2026-09-08

Status: runtime and attention-kernel feasibility passed; model-level AR/Uno comparison not started.

The first PyTorch installation copied large CUDA libraries to NTFS. A second attempt used per-file symlinks, but was still blocked by NTFS metadata operations: after roughly nine minutes the process had written only about 2 MB and had not installed torch's main module. Both owned attempts were stopped with their partial environments preserved. Installing the same cached packages with the canonical ext4 software-environment path completed in 0.942 seconds (29 packages). Installing via the external-volume symlink reproduced path-resolution overhead, so all executable commands now use the canonical path.

Runtime: `/home/jcole75/arc2026/work/runtime/uno-feasibility-20260908/bin/python`. Python 3.10.18; Torch 2.11.0+cu128; Transformers 4.55.0; NumPy 1.26.4; Flash-Attention 2.8.3. Models, HF caches, and experiment outputs remain on the mounted 8T volume. Shared environments were not modified. This environment uses symlinks to the existing uv software cache, which must remain available.

CPU imports of Torch, Transformers, safetensors, Flash-Attention, the pinned Uno engine, and its generation entry point passed. A model-free BF16 causal Flash-Attention test on the local RTX 3090 passed against FP32 PyTorch attention: maximum absolute error 0.00718164, mean 0.00035809, shape [1,128,8,128]. This establishes kernel compatibility only, not solver speed, exact token agreement, or accuracy.

The released diffusion adapter completed with SHA-256 `f22fbbc857bce91c6c3a29842932efb355a799c9ab2f1a061ee7917be2f44eb2`. After that verification, the owned downloader was transitioned to sequential HDD reconstruction with chunk-cache writes disabled. The existing verified files, partial files, and cache were preserved. The five large base-model shards are still pending; no model benchmark is permitted until the complete pinned manifest verifies.

The genuine AR control performs one target forward per decode token using the same Uno engine. Block-size-one diffusion remains an invalid AR control because it still performs draft and verification forwards. Initial comparison uses the frozen three prompt-only inputs, greedy decoding, FA2, concurrency one, and the preregistered 128-token runtime canary before a 512-token throughput test. These short limits are runtime diagnostics, not ARC solver budgets.

Evidence lives under `/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908`: `RUNTIME_READY.json`, `RUNTIME_INSTALLED_REQUIREMENTS.txt`, `RUNTIME_FA2_KERNEL_CANARY.json`, `RUNTIME_METADATA_RECOVERY.json`, `MODEL_DOWNLOAD_XET_PRE_HDD_TRANSITION.json`, and the frozen benchmark plan and prompts. No changes were made to GH200 reference settings or queued experiments. The stopped full120 run remains stopped.
