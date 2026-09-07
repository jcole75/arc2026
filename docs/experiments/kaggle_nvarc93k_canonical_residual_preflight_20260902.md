# NVARC93K canonical-primary residual fallback preflight

## External state

- Intended private kernel target:
  `jcole75/fork-of-93k-qwen-4b-final-l-64-128-noemb-lm-64e64c`
- State: pushed once as kernel version 2; visible smoke terminal `COMPLETE`;
  submitted exactly once as competition reference `55970979` at
  `2026-09-03T00:26:12.667Z` with description
  `NVARC93K_CANONICAL_PRIMARY_RESIDUAL_OPENCODE_L4X4_20260902`.
- Competition: `arc-prize-2026-arc-agi-2`.
- Requested machine: four Kaggle L4 GPUs (`NvidiaL4`), offline.

Kaggle retained the clone's immutable display title, `Fork of 93k qwen 4b
final L=64,128 noemb/lm 64e64c`, instead of the requested descriptive title.
This was the generic push wrapper's only post-push mismatch. A fresh remote pull
verified the exact target slug, private/offline state, `NvidiaL4` machine,
`nvidiaL4` notebook accelerator, pinned Docker image, and all requested data,
model, competition, and utility-kernel attachments. All 18 remote cell sources
equal the local source byte-for-byte; Kaggle only normalized notebook attachment
metadata, so the raw notebook-file hashes differ.

## Primary provenance

- Historical submission reference: `55728713`.
- Historical public score: `28.61`.
- Historical kernel version: 3, script version ID `344478753`.
- Historical notebook SHA-256:
  `8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8`.
- User clone SHA-256:
  `4cb3600c2111904711e49da55e712e1d9ce5f26cb9e866b02f25d0dd4b6f579d`.

The user clone differs from the scored notebook in one effective line: its
final `RESCORE_AUG_PERMUTE_N` is 1 rather than 2. The prepared candidate uses
the scored two-pass setting.

## Authoritative NVARC settings

The historical settings cell contained an earlier block followed by runtime
overrides. The candidate collapses those assignments into one block while
retaining the final scored behavior:

- 4 GPUs and singleton task/TTT/inference groups.
- 12-hour primary allowance with a 10-minute shutdown margin.
- 1,320 seconds maximum per task.
- 8,192-token maximum sequence length and two guesses.
- 4 training permutation passes: 32 augmented training rows.
- 2 inference permutation passes: 16 prompts per test item.
- 2 rescore permutation passes: 16 prompts per candidate.
- Combined inference-plus-rescore ranking (`both`, `score_kgmon`).
- Historical lexicographic task order.

The settings are resolved again at runtime, compared with the frozen expected
mapping, and hashed into the primary clock receipt. Any divergence aborts before
primary generation.

## Residual fallback policy

NVARC owns the full shared deadline, which now begins in the first executable
cell rather than after notebook setup. OpenCode can start only after the NVARC
process and its starter both return zero, the primary submission passes schema
validation and contains at least one nonzero grid, at least 70 minutes remain
*after the fallback server becomes ready*, and the primary contains explicit
empty slots. It receives atomic whole tasks and fills only those empty slots.
Every retained primary grid is hash-verified after every merge.

Input-copy grids remain primary answers because copying can be correct on ARC.
The `[[0]]` sentinel is considered empty only when it has zero matching decoded
occurrences in NVARC's sidecar, retaining a genuine decoded all-zero grid.

The attached OpenCode artifacts are content-gated:

- Runtime manifest SHA-256:
  `177b776917d4bd105dd03578c916cc48a4d7464609e264f0594b1ae062c8bc7a`.
- Qwen3.8 UD-Q4_K_XL GGUF size: `17,923,394,624` bytes.
- GGUF SHA-256:
  `bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372`.

Fallback errors preserve the last atomic primary-safe submission, including if
the historical `make_submission.py` step fails after useful partial output has
already been produced. Automatic sandbox fallback remains isolated; host
networking requires an explicit Kaggle-offline runtime assertion. Cleanup waits
for owned servers, escalates only for state-recorded PIDs whose `/proc` command
line still matches the expected `llama-server` and port, verifies exit, and
records the result in the final receipt.

## Prepared artifacts

- Source notebook:
  `notebooks/arc2026-nvarc93k-canonical-opencode-residual-l4x4-kaggle.ipynb`
  (`a91346061ccc86c9b4ac7e6cb69d742474fc0152a88fc10ef76ba8375abbcb05`).
- Builder:
  `scripts/create_nvarc93k_canonical_opencode_residual_notebook.py`
  (`08a6cff84d3273d1350ae2fb1c67df67659c178b167084d7c43b0ef292689ead`).
- Exported bundle notebook:
  `eval_out/kaggle_nvarc93k_canonical_residual_preflight_20260902/fork-of-93k-qwen-4b-final-l-64-128-noemb-lm-64e64c/arc2026-nvarc93k-canonical-opencode-residual-l4x4-kaggle.ipynb`
  (`db75a34701602797af2ac135c8ca9cda81830e490d4d08e3c7456442f994a81a`).
- Kernel metadata:
  `eval_out/kaggle_nvarc93k_canonical_residual_preflight_20260902/fork-of-93k-qwen-4b-final-l-64-128-noemb-lm-64e64c/kernel-metadata.json`
  (`f3d4f6e9bc50172fd5ff226487578158f081a964dd24f89c47d0c1d81b975b18`).

The bundle metadata binds the exact target slug, private/offline execution,
`NvidiaL4`, the competition, NVARC model, OpenCode runtime and GGUF datasets,
utility kernel, and pinned Kaggle Docker image. The notebook cells in the source
and export are identical; source attachments live in `kernel-metadata.json`.

## Verification

- Focused merge/fallback/builder/protocol/harness suite: 174 passed, 1 skipped.
- Ruff formatting and lint: passed.
- Nbformat validation: passed.
- Python AST parsing for every applicable code cell: passed.
- Deterministic regeneration reproduced notebook SHA-256
  `a91346061ccc86c9b4ac7e6cb69d742474fc0152a88fc10ef76ba8375abbcb05`.
- The authoritative settings cell has 40 uppercase assignments, each occurring
  exactly once; stale 1,200-second, 128-training-row, 8-rescore-prompt, and
  rescore-only values are absent.
- Hidden branch: NVARC first, residual holes-only fallback second.
- Visible branch: structural placeholder only; neither GPU solver starts.
- Appended code contains no query labels or scoring solutions.
- Kaggle accepted kernel version 2 and the visible public run completed in about
  22.84 seconds. Its log contains `VISIBLE_FAST_COMPLETE` and the final receipt
  records `fallback_requested=false`, `fallback_started=false`,
  `fallback_skip_reason="visible-run"`, 120 tasks, and 172 queries. No NVARC or
  OpenCode GPU solver was started in the visible run, and cleanup found no owned
  or forced PIDs.
- Kaggle quota moved from 56.4100372 to 56.4296806 GPU-hours used: the smoke cost
  0.0196433 GPU-hours and left 3.5703194 GPU-hours. No submission was made.

The 2026-09-02 refresh incorporated the latest hash-gated OpenCode runner,
protocol, and fallback sources after the atomic-tool work changed those local
files. The residual notebook does not enable the experimental atomic tool; its
default-off code path is behavior-neutral here. The refresh repaired generator
reproducibility and checkpoint-manifest binding without changing the frozen
NVARC primary settings or the holes-only fallback policy.

The user explicitly authorized the version-2 kernel push and later authorized
submission. Version 2 was submitted exactly once as reference `55970979`.
The status at receipt was `SubmissionStatus.PENDING`; never resubmit this
kernel version while that reference exists.
