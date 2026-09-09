# NVARC exact Python 3.11 runtime restoration plan

**Status: diagnostic reconstruction installed; CPU provenance validation passed.** The historical
2026-09-01 runtime remains unverified and is not being overwritten. The
authoritative receipts identify the historical local-3090 profile as
`/home/jcole75/arc2026/work/runtime/nvarc93k-kaggle2025-py311`, with Python
3.11.13, Torch 2.8.0+cu128, Transformers 4.55.4, TRL 0.22.2, PEFT 0.17.1,
Unsloth 2025.9.7, Unsloth-Zoo 2025.9.9, Flash-Attention 2.8.2, and Triton
3.4.0. The receipt binds the requirements, Qwen patch, and verified runtime
identity to these SHA-256 values:

| artifact | expected SHA-256 |
| --- | --- |
| `provenance/installed-requirements.txt` | `7cd739fccfd755840eff777f88bbb845312f87a385e1521bb236c98aafc4d420` |
| `provenance/qwen3.patch` | `33ac957107cd7e4477163072ea6dff5cb2744f00067e8a7b3aea3c89c91d3ad6` |
| patched `unsloth/models/qwen3.py` | `0c360b0a7c7ed47c05e113c300791a502c878f3087ab24dfd949855429fe0e30` |
| `provenance/verified-runtime-identity.json` | `25e85d697ff81d5edc717ed69ba68a894e214818c2e66f3d3f04f4c34692ea3b` |

The historical runtime directory was empty at the time of the initial
read-only preflight; that observation is retained in
`NVARC_RUNTIME_PREFLIGHT.json` and must not be confused with the separate
reconstruction now being installed at the same canonical target. The active
installer is `arc-nvarc93k-runtime-install-fixed-20260908.service`; its
the immutable runtime manifest, package metadata, patched Qwen source, and
`ptxas` gates now pass in the CPU validator. The model-free GPU canary and
one-task profile remain prepared, not executed. Python 3.11.13 is available at
`/home/jcole75/.local/bin/python3.11` through uv, but the checkout `.venv` is a
different Python 3.12 environment with drifted package versions (including
Transformers 5.5.0 and Unsloth 2026.4.2), so it is not used by the diagnostic
profile. The retained 8T smoke archive contains extracted notebook artifacts,
not the historical venv or provenance. This newly installed profile remains a
diagnostic reconstruction even if every gate passes.

The read-only receipt from the helper is
`/home/jcole75/arc2026/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_RUNTIME_PREFLIGHT.json`.
It is intentionally `blocked`; its failed gates are the missing historical
interpreter, missing `ptxas`, missing package metadata, and missing provenance.
The model directory itself is present, both safetensors are present, and its
config SHA-256 is
`932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0`.

## Historical discovery and newly reconstructed diagnostic recipe

The historical environment can be reconstructed as a new diagnostic profile
with network package installation. The executable recipe is
`scripts/prepare_nvarc93k_diagnostic_runtime_20260908.sh`; it defaults to the
canonical ext4 target above, leaves the 8T model/artifact directory untouched,
and is inert unless `--execute` is supplied. Every dependent pip stage receives
one constraints file containing all eight core pins, and the builder verifies
metadata versions plus `pip check` after installation:

```bash
scripts/prepare_nvarc93k_diagnostic_runtime_20260908.sh
scripts/prepare_nvarc93k_diagnostic_runtime_20260908.sh \
  --execute \
  --qwen3-patch eval_out/uno_nvarc_qwen3_4b_step93000_20260908/recovered_kaggle_utility_20260908/qwen3.patch \
  --flash-attn-wheel /path/to/explicit/flash_attn-2.8.2-cp311-wheel.whl
```

The recipe pins the historically recorded core stack, writes a diagnostic
requirements/constraints/freeze/manifest record, verifies the pins, runs
`pip check`, and does not download a model or launch CUDA. `--qwen3-patch PATH`
applies an explicitly supplied patch to a copy and atomically replaces the
installed Unsloth file only after patch success. `--qwen3-source PATH` remains
available for a complete trusted source file; `--allow-unpatched` is an
explicit diagnostic escape hatch.
The recovered Kaggle utility also pins and installs `numpy==2.2.6`,
`matplotlib==3.10.6`, and `scikit-learn==1.7.2`; the diagnostic builder
keeps those auxiliary pins in the same constraints file to prevent later
stages from drifting the core environment. The reconstructed constraints also
pin `torchao==0.13.0`: a later `torchao==0.18` can import-fail against this
Torch 2.8 stack (`ScalingType` is absent), so that dependency is validated
before any model import. This source change does not rewrite the already
repaired live environment.

The official Dao-AILab Flash-Attention v2.8.2 release metadata was checked
read-only at the GitHub releases API. It publishes cp311 CUDA 12 wheels for
Torch 2.4 through 2.7, but no Torch 2.8 cp311 wheel:
`eval_out/uno_nvarc_qwen3_4b_step93000_20260908/FLASH_ATTN_RELEASE_METADATA.json`.
The builder therefore refuses to compile or resolve Flash-Attention by default.
It accepts a caller-supplied wheel with `--flash-attn-wheel PATH` and installs
it with `--no-deps`, or requires the explicit
`--allow-flash-source-build` escape hatch for a constrained source build.

The read-only Kaggle kernel pull
`sorokin/pip-install-unsloth-flash-patch` recovered the exact historical patch
SHA `33ac957107cd7e4477163072ea6dff5cb2744f00067e8a7b3aea3c89c91d3ad6` and
the original patch command. Its full evidence is staged under
`eval_out/uno_nvarc_qwen3_4b_step93000_20260908/recovered_kaggle_utility_20260908/`.
That notebook uses a third-party prebuilt
`mjun0812/flash-attention-prebuild-wheels` Torch 2.8/cu128/cp311 wheel with
`--no-deps`; it is not an official Dao-AILab asset, so the builder never
downloads it automatically. Its notebook SHA is
`60f44fd0ab45a7b28a466714744039191b585e222a5c7ee7467bc936314dc1d8`.
The reconstructed profile remains diagnostic and `historical_match=false`.

This is a newly reconstructed diagnostic profile, not historical recovery. It
must be reported with `historical_match=false` even if all package pins and
the runtime import checks pass. The existing
`scripts/verify_nvarc93k_kaggle_runtime_20260901.py` remains a later
CUDA-facing verification step; the new preflight is deliberately CPU-only and
fail-closed before it.

Targeted local source inspection found no NVARC runtime builder or historical
Qwen patch. A read-only Kaggle utility pull subsequently recovered the patch
and is recorded above; it does not recover the missing venv or prove the
historical runtime was locally reproducible. `logs_e2e/kaggle_logs/scripts/kaggle_runtime_bootstrap.py` is a
generic Kaggle P100 wheelhouse bootstrap pinned to Torch 2.5.1/cu118, not this
NVARC stack. The NVARC push scripts identify Kaggle's private utility source
`sorokin/pip-install-unsloth-flash-patch` and Docker image, but they do not
contain a local venv recipe. The old-root recovery mount has the same empty
NVARC runtime directory.

The historical notebook and runner hashes also differ from the current
checkout (`b788a276...` and `0a0a8541...` respectively versus historical
`adf0ba84...` and `30399251...`). The derived timing notebook is therefore a
current-source diagnostic, not a claim of bit-identical reproduction of the
older scored run. Its manifest confirms no model was loaded, no GPU was
launched, and no query outputs or solutions were added by instrumentation.

## CPU-only command

This command is safe to run now and is expected to return exit code 2 while
the historical runtime remains absent; it writes the receipt outside the
runtime tree and performs no installation or CUDA/model operation:

```bash
python3 scripts/preflight_nvarc93k_runtime_20260908.py \
  --output eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_RUNTIME_PREFLIGHT.json
```

After the new builder has completed, use its separate provenance mode:

```bash
python3 scripts/preflight_nvarc93k_runtime_20260908.py \
  --profile diagnostic \
  --output eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_DIAGNOSTIC_RUNTIME_PREFLIGHT.json
```

The preflight uses package metadata and `importlib.util.find_spec` only. It
does not import Torch, initialize CUDA, open the notebook, read solutions, or
hash the multi-gigabyte model shards.


## Live validation and profile dispatch, 2026-09-09 01:15 UTC

The repaired diagnostic runtime passed the full import and GPU canary. Flash-Attention 2.8.2 on Torch 2.8.0+cu128 / local RTX 3090 produced BF16 causal attention at shape `[1,32,8,128]` with maximum absolute error 0.0076046 against FP32 SDPA (acceptance threshold 0.08). This validates the exercised kernel and imports, not NVARC accuracy. The retained first failure is `NVARC_GPU_CANARY_TORCHAO018_FAILURE.json`; the current successful result is `NVARC_GPU_CANARY.json`. The runtime remains `historical_match=false`.

Root dispatched the fresh no-score one-task profile under `arc-nvarc93k-stage-profile-torchao013-20260908.service`, controller PID 1149729 and notebook process PID 1150197. The process selected `8e5c0c38` and is in startup/imports at this observation; no measured stage timing or score is available yet. Frozen launch/validator copies and hashes are under `work/runtime/nvarc93k-profile-control-20260908`; the dispatch receipt is `eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_STAGE_PROFILE_DISPATCH.json`. It holds the shared local research GPU lock, preserving the pending Uno queue. The profile uses sibling extraction and cache directories, no `--clean`, unchanged notebook settings, query-input-only challenges, and a separately measured whole-process wall clock.


## First profile failure and short-IPC rerun, 2026-09-09 01:29 UTC

The first full profile failed during trainer dataset preparation, before a training update, with `multiprocess.Manager` parent `EOFError`. An isolated CPU reproduction using exactly its long 8T `TMPDIR` exposed the child error: `OSError: AF_UNIX path too long`. This is a local launch-path failure; it does not establish a Kaggle failure or model-quality problem. The 381.7295-second attempt and its partial timing record are retained as failed, with no score or valid completion claim.

`scripts/run_nvarc93k_with_short_ipc.py` supplies short, process-owned socket directories under `/run/user/1000` to both multiprocessing implementations. Generic data temporary paths, model weights, and offload/output directories remain on 8T. Both Manager round trips and Pool mapping passed on CPU with the original long data TMPDIR.

The fresh rerun is `arc-nvarc93k-stage-profile-shortipc-20260908.service` (controller 1154723, model process 1154947), output suffix `_shortipc`. It passed runtime/GPU gates and reached training setup with the same 32 augmentations and frozen timing notebook. At 01:29 UTC its Inductor compile worker was live. Compilation and storage contention remain in whole-process wall time; no completed stage fraction or model-speed improvement is claimed. `SHORT_IPC_REPAIR.json` and the refreshed dispatch receipt record the bindings.
