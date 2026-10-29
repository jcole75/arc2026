# Son's Flash-Next progress, 28–29 Oct 2026

This branch syncs the local Flash-Next tree (fnx, after 2052877) into `flashnext_vllm/`, adds the notebook builders and
entries, and records results. Everything in this note was measured on arc2-jobs boxes or offline from their outputs.

## Kaggle entries

| Date (UTC) | Entry | Score |
|---|---|---|
| 27 Oct | `arc2026-nvarc38-fnx-r64-v030-20261026`: NVARC38 + FN r64 (REAP-256 + MTP-1, 64 lanes) | **46.39** |
| 28 Oct | `arc2026-nvarc38-fnx-r64r-v030-20261028`: r64 + in-server roll + compact rejection | 39.03 |
| 29 Oct | 46.39 notebook + temperature 0.6 on every client request | pending |

r64r shipped a roll bug: every roll raised before installing the position offset. Rolled requests went on at the
wrong positions. It was fixed the same night; see "Roll" below.

## Harness results (eval60 = 60 tasks / 87 outputs; noise about ±5 outputs per arm)

- **Temperature 0.6** beats the model default of 1.0. Lattice's eval measured 83 vs 60 and 82 vs 71 of 172 on 2 seeds.
  On RTX eval60 the T 0.6 control scored 52.50, against r64 at T 1.0 on L4 at 25.0. The RTX box contributes part of
  that gap (it has 3x the KV, so outputs aren't preempted).
- **Code-verify** (`--code-verify`, jobs/fnx_tail_ab/code_verify.py): it ties its control, 44 vs 44 outputs. FN
  writes a `transform(grid)`; verified programs were right 44 of 51 times, but the control solves the same outputs
  directly. It costs tokens: 18 vs 4 capped first passes. Not shipped.
- **A colour-permuted whole-puzzle view** (`--color-perm 7`) is the best second sample. The union of first-pass
  answers right with the control: cperm 48, rot90 45, code-verify 43, from a control alone of 35. An earlier pair of
  identical runs went 18+18 → 26.
- **Merge order** (offline, eval60, with NVARC aug-6 answers):

| Merge | Score |
|---|---|
| [FN, NVARC, FN 2nd, NVARC 2nd] (current) | 54.17 |
| [FN, FN cperm, NVARC, NVARC 2nd] | 56.67 |
| Agreement vote over all four | 57.50 |

  A cperm pass that differs from a wrong first answer is right 12/39 times; NVARC's top answer is right 5/39 on the
  same outputs. This agrees with Lattice's 22–33% for independent reruns vs 3–6% for the follow-up turn.
- **Timed 6 h eval120** (the Kaggle-scale clock):
  - NVARC + r64 + T 0.6 + code-verify scored 40.56, ran out of clock and had no crash. The 46.81 reference is the D3
    stack (GDN replay + compact rejection).
  - FN alone, untimed, two full passes on RTX scored 42.50 on eval120.

## KV and speed levers on 4x L4 (r64 arm, eval60 entry client, 125-min window)

Per-engine KV at max_model_len 98,304; the baseline is 1,856,272 tokens (18.86x).

| Lever | KV / engine | Effect | Status |
|---|---|---|---|
| FP8 indexer + KV block 1280 | 1,963,008 (19.97x, +5.8%) | Accuracy-neutral on 49 capped traces (same 9/49) | ready |
| Compact rejection, exact thinking budget (`compact_reject.py`) | — | 818 vs 769 tok/s; 43.33 vs 37.5 on eval60 | ready |
| FP8 indexer + 1280 + compact rejection ("base v1") | 1,963,008 | 854 tok/s (steady 798); 5 preemptions vs 21 | ready |
| `state_slots.py` (PLE short-conv + indexer ring in private slots) | 1,917,468 (19.51x, +3.3%) | Warm-up crash fixed (clamp to slot 0); slot blocks subclass KVCacheBlock | box-proven |
| `gdn_spec_private.py` (MTP column 1 of the GDN state in compact private buffers; needs GDN replay) | 1,939,269 (19.73x, +4.5%) | Bitwise check vs replay alone: 72 verify + 528 flush, 0 bad | box-proven |
| `host_tier.py` (preempted lanes' blocks swapped to pinned host RAM, restored with no recompute) | parked requests | arc2fnx-hosttier2-1029: 4 swap-outs, 3 swap-ins, all checksums ok (one with MTP acc 2, 73 states re-canonicalised). 57–81 ms out and 61–63 ms in per 0.36 GB (~5–6 GB/s per TP rank), vs ~35 s to recompute a 65–69k request on the stock engine | box-proven |
| `kv_roll.py` (keep the last 32k at 64k, 2k refresh, GDN state kept) | caps lanes at ~64k | +6.6% tok/s, preemptions 4 vs 21; eval60 41.67 vs 43.33 (noise) | fixed; needs another A/B |
| GPU memory utilization 0.97 | +1.9% | MTP drafter prefill OOM (80 MiB short) on the fly box | dropped |

Two bugs found on boxes are fixed in this sync:

- **Uniform spec groups.** The worker can see a GDN group as vLLM's `UniformTypeKVCacheSpecs` while the scheduler
  sees `MambaSpec`. kv_roll and host_tier now read each layer's own spec.
- **Slots dataclass.** vLLM 0.30's `KVCacheBlock` is a `slots=True` dataclass, so a plugin cannot tag a block with a
  new attribute. state_slots and gdn_spec_private now use a subclass or `pool=`.

Gotcha: Git Bash rewrites `--env X=/kaggle/...` into `C:/Program Files/Git/kaggle/...`. Submit with
`MSYS_NO_PATHCONV=1` or from a Python subprocess.

Running tonight (29 Oct, L4 eval60, same client):
- **v2:** base v1 + GDN replay + gdn_spec_private + state slots.
- **v1 + host tier:** 12 GiB per engine.
- **v2 + keep192:** `masks/repair/keep192_reap.json`, a strict subset of keep256_reap, cut by REAP rank within each
  layer.

## Where things are

- **Plugins:** `flashnext_vllm/fnx/plugins/arc2_fnx_plugins/`. Each plugin is env-gated and registered in
  `__init__.py`; the docstrings document the env flags. Stub tests are in `fnx/plugins/tests/test_stub_*.py` (CPU
  torch).
- **Eval harness:**
  - `jobs/fnx_acc_k340/fnx_acc.py`: arms, `FNX_ACC_GPUS=1` for RTX, roll/slots modifiers, the KPROF profiler branch.
  - `jobs/fnx_tail_ab/`: `direct_arm_cv.py` (`--code-verify`), `code_verify.py`, `score_harness.py` (scores plus
    cross-arm unions), `make_bundle.py`.
- **Kaggle stacks:** `jobs/fnx_s48_kaggle/` (r64 / r64d3 / r64r / r64k / r64fly configs, rehearse_r64.py).
- **Notebook builders:** `scripts/build_r64cv.py`, `build_r64cv_timed.py` and `build_r64d3t.py` patch proven notebooks
  cell by cell instead of rebuilding them.
- **Research:** `research_reports/`, in this folder:
  - "ARC AGI 2 harness strategies": a literature scan plus a ranked experiment list;
  - "FN harness prompts and guardrails": the current harness verbatim, known defects and ranked changes.

RTX boxes (rtx6000x1, $1.20/h) serve the same r64 stack at TP1 with 64 lanes. They decode about 1.26x a 4x L4 box,
with 61 lanes of KV at 98k. They need `TORCH_CUDA_ARCH_LIST=12.0` and `VLLM_USE_FLASHINFER_SAMPLER=0`, because the
FlashInfer sampler's JIT rejects SM120. Use them for harness A/Bs, not for speed numbers.
