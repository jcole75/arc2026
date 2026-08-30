# DRM 512-width Training Plan — Concept-Forge + NVARC v2 + ARC-AGI-Mega (revised with actual DRM codebase)

## Goal
Train and compare smaller DRM (Denoising Recursion Models) at **width 512, ID-free** across the new synthetic dataset [jcole75/arc-concept-forge-validated-20260802](https://www.kaggle.com/datasets/jcole75/arc-concept-forge-validated-20260802/data?select=README.md) plus the established reconstructed NVARC v2 (`mindware/nvarc-augmented-rebuilt-v2-balanced`) and `mindware/arc-agi-mega`, with strict exclusion of ARC-AGI-2 eval holdout-30 tasks. DRM 512 ID-free is `configs/arch/drm_support_w512_c4.yaml` (`hidden_size=512, num_heads=8, L_cycles=4, puzzle_emb_ndim=0, support_context:true, support_encoder_channels:64`).

## Success Criteria
- DRM-512 config pinned and training on at least 4 dataset arms (v2-only, mega-only, concept-forge-only, mixed) with identical hyperparameters except data source.
- All training data filtered to exclude the 30 holdout IDs from `eval_holdout30/holdout_ids.txt` / `manifest.json` (NVARC v2 already does; same filter applied to concept-forge and mega slices).
- Holdout evaluation reported as an **unbiased aggregate benchmark** (fixed manifest, not targeted task picks) using `dataset/build_arc_eval_suite.py` + `adapt_and_evaluate_checkpoint.py` (short 0-aug curve) and, for selected checkpoints, the 1k-view AIRV snapshot. No model selection on that holdout.
- Artifacts reproducible: per-arm checkpoint (`checkpoints/step_*`), `mixture_manifest.json`, `adapt` report, and `holdout30_metrics.json` comparable to `docs/t5gemma2_diverse_comparison.md` / `docs/t5gemma2_threeway_1m_summary.md`.

## Context And Current Facts
- **Actual DRM codebase:** `C:\Users\jcole\Documents\arc2026\drm\DenoisingRecursionModels` (WSL: `/mnt/c/Users/jcole/Documents/arc2026/drm/DenoisingRecursionModels`), vendor of `https://github.com/wwwwwwwwz/DenoisingRecursionModels` at commit `UPSTREAM_REVISION`. Entry point is `pretrain.py --config-name cfg_pretrain arch=drm_7m` (hydra), not `TRM/pretrain-no-eval.py`. The NVARC local copy `external/TinyRecursiveModels` is empty and irrelevant.
- **Width 512 ground truth:** `configs/arch/drm_7m.yaml`: `hidden_size: 512, num_heads: 8, H_cycles:3 L_cycles:4, L_layers:2, halt_max_steps:16`, diffusion `cosine` over 1000 steps. `drm_14m.yaml` is 768/12/6 (3.4× dense compute). Support ID-free sweep arms exist as `drm_support_w512_c4.yaml` (`puzzle_emb_ndim:0, support_context:true, support_encoder_channels:64`). The current broad recipe is `configs/cfg_pretrain_80_15_5.yaml` (`arch: drm_width_1024, 16 heads, 6 recurrences, 100k steps, global_batch_size 256`).
- **Pretraining mixture (existing):** `dataset/build_hf_arc_mixture.py` builds a family-balanced 50k-family corpus: **80%** `mindware/nvarc-augmented-rebuilt-v2-balanced` (40k families, pinned rev `a748322f...`), **15%** `mindware/arc-agi-mega` (7.5k, rev `d5c0d624...`, 190 gzip shards, shuffled), **5%** `mindware/nvarc-arc-gen-v2-addon` (2.5k, rev `434399a...`, 2 shards). Allocation uses deterministic windows across the full row range (not early-stop streaming). Writes `mixture_manifest.json` with per-file quotas, SHA-256 fingerprints, and `PuzzleDatasetMetadata`.
- **Concept-Forge validated dataset:** Kaggle `jcole75/arc-concept-forge-validated-20260802` — new synthetic ARC data. Not yet cached locally. Format to be verified (assume ARC JSON or NVARC messages; may need a new `row_parser` in `build_hf_arc_mixture.py`). This is distinct from the existing 5% addon.
- **Holdout handling:** NVARC v2 train split already excludes holdout30 (see `docs/nvarc_diversification_plan_progress.md` — holdout is 30 tasks with 8×2,14×3,5×4,2×5,1×6 pairs; raw JSON must be read directly). The brief `drm/DRM_ARC_AGI2_Coding_Brief.md` confirms the heavy protocol used 300K finetune epochs + 1k augs to reach 24.9% pass@2 at 14M — not a Kaggle-12h number — and sets the practical capacity range at 28–56M. For 512-width we stay at ~7M to isolate data effects, not capacity scaling.
- **Prior three-way signal:** `docs/t5gemma2_threeway_1m_summary.md` (1M rows, 666k nvarc / 333k mega) had 0 exact on holdout30 at 25k steps for all arms — pixel/shape only early signals. Supports short DRM arms before scaling.

## Constraints And Non-goals
- **Leakage constraint:** No ARC-AGI-2 eval holdout-30 task may appear in any training shard. Filter by `task_id` against `holdout_ids.txt` at build time; audit after.
- **DRM scope:** 512 width only. No 768/1024/1280 sweep in this phase (width A/B per the coding brief are follow-ups).
- **Non-goals:** Not modifying concept-forge generation; not re-tuning the 1024 broad recipe's LR/WD; not claiming private-leaderboard gains from a targeted run.
- **Compute:** GH200 is the canonical trainer for the broad recipe (retains ~63 GiB, eval batch must be ≤64 alongside it). Plan for GH200 100k-step runs where available, with smaller 25–50k smoke arms for fast data comparison. Local RTX 4070 can run the 512 slim smoke.

## Key Decisions
| Decision | Recommended | Why | Alternative rejected |
|---|---|---|---|
| **DRM 512 arch** | `drm_support_w512_c4` (ID-free, `hidden_size:512, num_heads:8, L_cycles:4, puzzle_emb_ndim:0, support_context:true`) — use as the baseline per user choice | ID-free removes the per-task embedding table, forces generalization via support encoder, matches the intended 512 sweep arm; `drm_7m` is retained only as an ablator if needed | `drm_width_1024` override or plain `drm_7m` with embedding table — conflates width with embedding-table memorization |
| **Data interface** | Extend `dataset/build_hf_arc_mixture.py` with a fourth `SourceSpec` for concept-forge (`row_parser` TBD after README inspection) rather than forking a separate builder | Reuses family-balanced allocation, deterministic windows, and `mixture_manifest.json` auditing already in the 80/15/5 builder | Separate `SDG/scripts/build_drm512_datasets.py` — would duplicate allocation logic and lose manifest parity |
| **Holdout filter location** | Filter inside `build_hf_arc_mixture.py` when enumerating rows (drop any `task_id` in holdout set) + post-build audit `grep` | Fails early; covers augmented views (one family ID → many stochastic views) | Filter in dataloader only — leaves artifacts leaky |
| **Arm design** | 4 mandatory + 2 optional, all at fixed 50k families (or 25k for fast smoke): (1) nvarc_v2-only, (2) mega-only, (3) concept-forge-only, (4) 80/15/5+concept-forge mixed (or 70/15/10/5 if concept-forge is large), (opt 5) v2+concept-forge, (opt 6) mega+concept-forge | Covers isolating each source and the joint benefit question; keeps family count constant like the 50k mixture | Variable family counts per arm — confounds size vs source |
| **Balancing** | Keep the 80/15/5 as the reference mixed arm; add a second mixed arm that replaces the 5% addon with concept-forge or uses 80/10/10 (v2/mega/concept-forge) to keep total 50k families | Preserves comparability to the broad recipe; concept-forge size will dictate whether 5% is representative | Naive concatenation — biases to largest source |
| **Evaluation protocol (unbiased aggregate)** | **Benchmark** = fixed suite via `dataset/build_arc_eval_suite.py` (holdout30 + hard100, `--num-aug 0` short curve) + `adapt_and_evaluate_checkpoint.py` (64 adapt epochs, frozen backbone, mean-init task embeddings, fixed seed). Report `summary` over the full suite + per-cohort. **Diagnostic** = targeted `--games game_a,...` runs on suspected mechanics (e.g. `ci01` size-change) — never reported as benchmark score | Per `arc-local-benchmarking` skill: separate benchmarks from diagnostics; no cherry-picked holdout selection; comparable checkpoint curves | Using 1k-view AIRV plus full TTT as the only metric for small 512 smoke — too expensive, masks coverage vs rerank effects |
| **Compute parity** | Same `cfg_pretrain_80_15_5` schedule for all arms (100k steps target, `global_batch_size 256` on GH200, `lr 1e-4, 2000 warmup, 0.1 min ratio`, `weight_decay 0.1`) but allow a 25k smoke budget for fast iteration | Makes data the independent variable; matches upstream broad recipe | Tuning LR per arm — confounds data vs hparam |

## Recommended Approach
1. **Discover & fetch** — download concept-forge Kaggle dataset, read `README.md` + file list, note columns (`task_id`/`puzzle_name`, grid encoding, row count). Confirm its `task_id` namespace vs holdout30. Inspect `drm/DenoisingRecursionModels/configs/arch/drm_support_w512_c4.yaml` (already pinned; `drm_7m` is ablator only).
2. **Extend the mixture builder** — add concept-forge as `SourceSpec(name="concept_forge", dataset_name="jcole75/arc-concept-forge-validated-20260802", weight=..., row_parser=...)` with its HF/Kaggle revision; handle holdout filtering there.
3. **Build filtered local mixtures** — run `python -m dataset.build_hf_arc_mixture --total-families 50000` (or 25000 for smoke) per arm with exact weighted counts; verify `mixture_manifest.json` and holdout audit.
4. **Train DRM-512 ID-free arms** — `torchrun pretrain.py --config-name cfg_pretrain_80_15_5 arch=drm_support_w512_c4 data_paths=[arm_dir] max_steps=25000 checkpoint_interval_steps=5000` (GH200) or 10-step smoke locally. Log dense/sparse params, FLOPs, wall clock.
5. **Unbiased aggregate eval** — build the fixed eval suite once (`build_arc_eval_suite.py --num-aug 0`), then `adapt_and_evaluate_checkpoint.py --checkpoint <step> --data-path <suite> --adapt-epochs 64` for every arm's latest checkpoint; for a subset, run the 1k-view single-snapshot AIRV (`cfg_full_ttt_airv_eval`). Compare `summary.md` top line + per-game deltas across arms using identical `--max-actions/--bfs-timeout-cap/--batch-size` equivalents.
6. **Report** — `docs/drm512_concept_forge_comparison.md` modeled on `t5gemma2_threeway_1m_summary.md`, with source mix, throughput, internal loss, and **aggregate benchmark** holdout curves + leakage audit. Label any targeted runs as diagnostic-only.

## Work Plan
**Phase 0 — Discovery (1–2h, no GPU)**
- `kaggle datasets download jcole75/arc-concept-forge-validated-20260802 -p /tmp/cf && unzip -l; head` README + one data file. Record `task_id` format, grid size, row count.
- Confirm width: `cat drm/DenoisingRecursionModels/configs/arch/drm_7m.yaml` (512/8/4) and `drm_support_w512_c4.yaml`. Verify `UPSTREAM_REVISION`.
- Fetch holdout list: raw read of `mindware/nvarc-augmented-rebuilt-v2-balanced/eval_holdout30/{challenges,solutions}.json` → `data/holdout30_ids.txt`.
- Check overlap: does concept-forge contain any holdout IDs? (likely no, but audit required).
- *Output:* short discovery note with schema + field confirmation.

**Phase 1 — Mixture builds (2–4h, light CPU)**
- Edit `drm/DenoisingRecursionModels/dataset/build_hf_arc_mixture.py`: add `SourceSpec` for concept-forge, implement its `row_parser` (likely `arc_json` or `messages`), add `holdout_ids` filtering in the row enumeration loop.
- For each arm, run (example):
  ```bash
  PYTHONPATH=. python -m dataset.build_hf_arc_mixture \
    --output-dir data/drm_hf_concept_forge_only_50k \
    --total-families 50000 --seed 42
  ```
  Vary `--sources` / weights to produce: `nvarc_only`, `mega_only`, `concept_forge_only`, `mixed_80_15_5` (reference), `mixed_70_15_15` (v2/mega/cf). Keep 50k families for broad parity; also produce 10k smoke variants.
- Verify: `cat data/drm_hf_*/mixture_manifest.json | jq`, `wc -l`, and leakage check `python -c "ids=set(open('data/holdout30_ids.txt').read().split()); assert not any(...)"`.
- *Output:* per-arm `data/drm_hf_*` dirs + manifests.

**Phase 2 — DRM-512 ID-free smoke (30m)**
- 10-step smoke on one 1k-family shard:
  ```bash
  torchrun --nproc-per-node 1 pretrain.py --config-name cfg_pretrain_80_15_5 arch=drm_support_w512_c4 \
    data_paths=[data/drm_hf_concept_forge_only_50k] max_steps=10 checkpoint_interval_steps=5
  ```
- Check log prints dense/sparse params, FLOPs/step, and `checkpoints/step_10` is optimizer-resumable (`puzzle_emb_ndim:0` should show zero sparse params).
- Optional ablator: repeat with `arch=drm_7m` to contrast embedding-table vs ID-free.
- *Output:* smoke logs + checkpoint.

**Phase 3 — Training arms (GPU-bound)**
- Launch per arm on GH200 (or local for smoke):
  ```bash
  torchrun --nproc-per-node 1 pretrain.py --config-name cfg_pretrain_80_15_5 arch=drm_support_w512_c4 \
    data_paths=[data/drm_hf_<arm>_50k] max_steps=25000 checkpoint_interval_steps=5000 checkpoint_path=checkpoints/drm512_<arm>
  ```
  Keep `global_batch_size`, `lr`, `weight_decay`, `ema`, `seed` identical; only `data_paths` and `run_name` differ.
- Order: `nvarc_only` baseline + `concept_forge_only` first (validate pipeline), then `mega_only` and `mixed_*`.
- *Output:* `checkpoints/drm512_*/step_*`, wandb links, `results/` if eval enabled.

**Phase 4 — Uniform aggregate evaluation (CPU/GPU, 1–2h after training)**
- Build fixed suite once:
  ```bash
  python -m dataset.build_arc_eval_suite \
    --arc2-challenges data/eval_holdout30/challenges.json \
    --arc2-solutions data/eval_holdout30/solutions.json \
    --arc15-challenges data/arc15_hard100/challenges.json \
    --arc15-solutions data/arc15_hard100/solutions.json \
    --output-dir data/arc_checkpoint_eval_suite --num-aug 0
  ```
- For each arm's latest checkpoint:
  ```bash
  python adapt_and_evaluate_checkpoint.py \
    --checkpoint checkpoints/drm512_<arm>/step_25000 \
    --data-path data/arc_checkpoint_eval_suite \
    --output-dir results/drm512_<arm>_adapt64 --adapt-epochs 64
  ```
- For a subset, run single-snapshot AIRV: `evaluate_checkpoint_ensemble.py --config-name cfg_full_ttt_airv_eval` on the 1k-view suite.
- Produce per-arm `results/.../evaluators/ARC/submission.json` + machine-readable metrics; compare aggregate `summary` lines with identical batch/aug settings. Do **not** cherry-pick tasks; any targeted `--games` run is labeled diagnostic-only.
- *Output:* per-arm `holdout_metrics.json` + aggregate table.

**Phase 5 — Reporting & audit (30m)**
- Write `docs/drm512_concept_forge_comparison.md` with mixture manifests, training config, throughput, internal vs aggregate benchmark tables, and leakage audit (holdout IDs not in any train shard).
- Use restrained language per benchmarking skill: "Improved on fixed holdout30+hard100 aggregate" only if the fixed-slice benchmark improves; otherwise "Neutral" or "Diagnostic improvement". Note that 0-exact at small scale is expected (cf. 1M three-way) — pixel/shape are early signals.
- *Depends on:* Phase 4.

## Validation Plan
- **Phase 0:** `kaggle datasets list -d` + `head` on README/one data file; `ls drm/DenoisingRecursionModels/configs/arch/drm_7m.yaml`; `cat drm/DenoisingRecursionModels/UPSTREAM_REVISION; python -c "import json; print(json.load(open('data/arc_checkpoint_eval_suite/manifest.json')))"`
- **Phase 1:** `jq .mixture_manifest.json`, `wc -l`, and `python -c "ids=set(open('data/holdout30_ids.txt').read().split()); ..."` must be 0; spot-check 3 random families for rectangular `0-9` grids.
- **Phase 2:** 10-step smoke completes, writes `checkpoint/step_10/all_config.yaml` and `latest_checkpoint.json`, log contains `dense params / sparse params / FLOPs`.
- **Phase 3:** Per-arm log shows decreasing `stablemax_cross_entropy`, checkpoint exists, GH200 memory stable (eval batch ≤64 alongside retained trainer).
- **Phase 4:** `cat results/drm512_*/evaluators/ARC/metrics.json | jq` — compare full-suite pass@1/2 and per-cohort (holdout30 vs hard100) with identical adapt epochs; verify logs contain fixed suite size and `batch_size=...`.
- **Phase 5:** `docs/drm512_concept_forge_comparison.md` renders and contains the leakage audit and the "benchmark vs diagnostic" labeling.

## Risks / Rollback
- **Concept-forge format mismatch** — may need a new `row_parser` (Parquet vs JSONL, digit-string grids vs nested lists). *Mitigation:* Phase 0 discovery before builds; implement parser as a small PR to `build_hf_arc_mixture.py`. Rollback: run nvarc+mega arms first while fixing parser.
- **Holdout via augmentation** — color/dihedral aug of a holdout family is still leakage; filtering by `task_id` before augmentation prevents it.
- **GH200 contention** — broad 100k runs are long; use 25k smoke for fast data comparison first.
- **Zero-exact noise** — small 512 at small steps will likely show 0 exact; avoid over-interpreting <2pp pixel deltas. Report CIs or mark as provisional.
- **Rollback:** All changes are additive under `data/drm_hf_*`, `checkpoints/drm512_*`, `results/drm512_*`, `docs/drm512_*`; `git clean -fd` on those prefixes reverts. No shared DRM code is overwritten until validated.

## Open Questions
- **Concept-forge weight:** Is 5% (matching the current addon) representative, or should the mixed arm use 10–15% given its validated quality? Depends on its family count (Phase 0).
- **ID-free vs embedding table:** Should the 512 comparison use `drm_7m` (with `puzzle_emb_ndim=512`) or `drm_support_w512_c4` (`puzzle_emb_ndim:0`, support encoder) for better generalization? Recommend `drm_7m` for parity with the paper's 7M baseline, then one `w512_c4` ablator.
- **Revision pinning:** What HF revision should be pinned for concept-forge? Use the Kaggle dataset's current revision or a downloaded snapshot hash.

---
*Plan file:* `.agents/plans/2026-08-05-drm512-concept-forge.md` — await approval before any training. No TRM `external/TinyRecursiveModels` path is used; DRM lives at `C:\Users\jcole\Documents\arc2026\drm\DenoisingRecursionModels`.
