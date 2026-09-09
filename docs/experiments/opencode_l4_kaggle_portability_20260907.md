# OpenCode L4 Kaggle portability checkpoint — 2026-09-07

The Vast original OpenCode run and the visible Kaggle L4 smoke use different
inference stacks.  Vast is running Qwen3.8-27B NVFP4 through vLLM 0.27.1,
Qwen3 tool parsing, TP4, MTP2, and an 8 GiB KV reservation.  The live Vast
host reports four L4 GPUs with driver 595.84 and CUDA 13.2; the vLLM Python
environment reports Python 3.10.12 and PyTorch 2.13.0+cu130 (CUDA 13.0 in the
wheel).

The existing visible Kaggle L4x4 smoke is a useful hardware and runtime
reference, but it does not validate this vLLM path.  Its recorded evidence is
four NVIDIA L4 devices with 23,034 MiB each, llama.cpp 0.2.0-dev, the Qwen3.8
27B UD Q4_K_XL GGUF, and four llama.cpp HTTP servers becoming ready after
about 199 seconds.  The log does not record the Kaggle NVIDIA driver/CUDA
versions, a vLLM import, a vLLM server start, or NVFP4/compressed-tensors
support.  Therefore a successful Vast run cannot be treated as proof that a
Kaggle submission can start the same vLLM backend.

The staged diagnostic kernel is
`scripts/kaggle_l4_vllm_compat_diagnostic_20260907.py`.  It is read-only with
respect to the model/runtime: it does not install packages, scan the input
tree, download a model, start vLLM, or generate tokens.  It reports
`nvidia-smi`, `nvcc`, Python, package availability, torch CUDA/device details,
the vLLM CLI version, and the known OpenCode runtime paths.  Each subprocess is
bounded and the intended runtime is under two minutes with a five-minute review
cap.

The private L4x4 bundle is staged at:

`dist/kaggle-kernels/arc2026-l4-vllm-compat-diagnostic-20260907/`

Its metadata requests `machine_shape: NvidiaL4`, notebook accelerator
`nvidiaL4`, offline execution, no model sources, and no default datasets.  It
has not been pushed.  After review, the exact export/push sequence would be:

```bash
.venv/bin/python scripts/export_kaggle_notebook.py \
  --source scripts/kaggle_l4_vllm_compat_diagnostic_20260907.py \
  --output-dir dist/kaggle-kernels \
  --kernel-id jcole75/arc2026-l4-vllm-compat-diagnostic-20260907 \
  --title "ARC2 L4x4 vLLM compatibility diagnostic" \
  --machine-shape NvidiaL4 --accelerator nvidiaL4 \
  --no-default-datasets --no-default-models --offline

PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/push_kaggle_kernel.py \
  --source scripts/kaggle_l4_vllm_compat_diagnostic_20260907.py \
  --output-dir dist/kaggle-kernels \
  --kernel-id jcole75/arc2026-l4-vllm-compat-diagnostic-20260907 \
  --title "ARC2 L4x4 vLLM compatibility diagnostic" \
  --machine-shape NvidiaL4 --accelerator NvidiaL4 \
  --no-default-datasets --no-default-models --offline --timeout 300
```

The push command is intentionally a follow-up action.  Before a real model
submission, the diagnostic must show the Kaggle image's driver/CUDA stack and
whether the installed vLLM, torch, compressed-tensors, and FlashInfer pieces
are present.  A subsequent smoke can then start one exact TP4 server with a
small bounded configuration and issue one label-free request; it should fail
closed before any competition submission if that compatibility test fails.

The read-only artifact inventory is
`eval_out/kaggle_l4_vllm_compat_diagnostic_20260907/ARTIFACT_INVENTORY.json`.
It records the exact remote-only model manifest and confirms that no matching
offline Kaggle runtime/model bundle is currently staged.

## Canonical Kaggle diagnostic result

The diagnostic was run as the existing canonical private kernel
[`jcole75/arc2-l4x4-vllm-compatibility-diagnostic`](https://www.kaggle.com/code/jcole75/arc2-l4x4-vllm-compatibility-diagnostic),
version 1.  The staged slug was not used, and no competition submission was
made.  The run was private, offline, GPU-enabled, and used the `NvidiaL4`
machine shape.  Its output receipt is
`eval_out/kaggle_l4_vllm_compat_diagnostic_20260907/RESULT_RECEIPT.json`.

The image evidence is four L4 GPUs, driver 580.159.04 with CUDA 13.0, and
`nvcc` 12.8.93.  Python is 3.12.13 on glibc 2.35.  The installed torch is
exactly `2.10.0+cu128`, built with CUDA 12.8; CUDA is available and all four
devices report compute capability 8.9.  `transformers` and `triton` are
present, but `vllm`, `flashinfer`, `compressed_tensors`, and `xformers` are
absent.  The vLLM CLI is absent, and none of the expected OpenCode/bwrap/proot
runtime paths exists in the image.  The diagnostic loaded no model, attempted
no generation, and used no network; it completed in 7.88 seconds.

This means the current Vast vLLM/NVFP4 stack cannot be transferred to Kaggle
by copying the existing runtime.  A real Kaggle run requires a staged runtime
and compatible model artifact, followed by a short label-free TP4 startup and
single-request smoke.  Until that smoke passes inside the competition image,
Vast solve speed and score remain independent of Kaggle portability.
