# ARC Scaling Run Instrumentation Plan

## 0. Status Snapshot
- ✅ Phase orchestration emits zero-shot, AIRV-only, TTFT-only, and TTFT+AIVR rows (with visuals disabled during scaling runs).
- ✅ Training worker exports batch geometry, runtime, token counts, parameter counts, and loss metrics; TTFT per-task rows are logged via the collector.
- ✅ OOD evaluation helper runs for each scaling phase when the panel resource is available.
- ✅ Compute-derived quantities (Bcrit/Smin/Emin, Cmin, convergence factor) now populate per-phase rows via training-worker gradient norm heuristics.
- ⏳ Remaining: improve inference token accounting, add true gradient-noise probes/NVML energy, and fit α exponents/frontier gaps.

_Last updated: 2025-09-24 11:21:16Z

## 1. Goals
- Support reproducible scaling-law experiments across the **five** sequential phases: **pretrain → zero-shot → AIRV-only → TTFT-only → TTFT+AIVR** for the T5Gemma family (starting with `t5gemma_2b`).
- Capture the smallest telemetry set that still recovers **L(N)**, **L(D)**, **L(Cmin)**, compute-efficient frontiers, and TTFT/AIRV deltas, while remaining tractable for a single developer to build and maintain.
- Preserve the legacy single-phase pipeline path when scaling mode is disabled.

## 2. High-level Architecture (Lean)
- **Scaling config**: Optional `scaling` block inside model configs, plus lightweight env overrides (`SCALING_ENABLED`, `SCALING_PHASES`, `SCALING_EVAL_FRACTIONS`, etc.). Defaults keep extra work off unless explicitly enabled.
- **Phase controller**: A minimal addition to `src/main.py` that iterates the ordered phases, toggles TTFT/AIRV flags, tracks checkpoints, and passes a compact context object to training/inference helpers.
- **Metrics collector**: New module (`src/modules/scaling_logging.py`) that centralises metrics accumulation, computes derived scaling-law quantities, and emits artefacts under `${ARC_SCALING_LOG_DIR}`.
- **Instrumentation scope**: Reuse existing code paths (`distributed_executor`, `training_worker`, AIRV, TTFT) with targeted hooks to capture the requested metrics. Scaling runs skip visualization generation to keep turnaround fast.

### Inference defaults
- All scaling phases run with **single generation** and **beam size = 1**. Decoding remains deterministic unless AIRV explicitly adds stochasticity.
- We skip extra validation splits; TTFT, AIRV, and the OOD panel supply evaluation signals. Metrics that rely on eval sets remain optional fields.

### OOD panel
- The papers in `docs/pdfs/` motivate why we need an out-of-distribution (OOD) checkpoint, but the actual panel lives under `data/ood_panel/` (expected files: `challenges.json` and `solutions.json`). When present, the pipeline loads that fixed bundle after each inference-capable phase (zero-shot, AIRV-only, TTFT-only, TTFT+AIVR), runs a lightweight eval, and logs `ood_panel_*` metrics. If the directory is missing, the helper skips OOD evaluation and the run proceeds on the standard `ARC_DATA_PATH` data only.

## 3. Artefact Outputs
1. **Per-phase CSV** – `${ARC_SCALING_LOG_DIR}/scaling_metrics.csv`
   ```
   run_id,phase,time_start,time_end,duration_s,
   commit_sha,git_branch,git_dirty,
   seed_global,seed_data,seed_ttft,
   host_count,devices_per_host,world_size,
   device_type,vram_gb,driver_version,cuda_rocm_xla_version,
   scaling_enabled,scaling_phases,
   model_name,param_count_total,param_count_non_embedding,param_count_embeddings,
   param_count_trainable,num_layers_enc,num_layers_dec,d_model,num_heads,ffn_proj,gated_ffn,
   checkpoint_source_phase,checkpoint_step,
   optimizer,lr,betas_or_momentum,weight_decay,grad_clip,
   grad_ckpt,precision_mode,activation_recompute,
   tokens_total,tokens_per_step,seq_len_effective_mean,context_length,
   steps_total,microbatches,global_batch_size_effective,Bcrit_estimate,B_over_Bcrit,
   throughput_tokens_per_s,examples_per_s,
   compute_c_raw,compute_cmin,compute_columns_used,
   Smin_estimate,Emin_estimate,convergence_factor,
   device_hours,energy_kwh*,flops_total_est,tflops_per_device_est,
   gpu_mem_max_gb,gpu_util_avg_pct,cpu_util_avg_pct*,
   dataset_mixture_json,unique_tokens_seen,epochs_over_unique,dedup_ratio,
   regime_tag,overfit_ratio_deltaL,alphaN_hat,alphaD_hat,alphaS_hat,alphaB_hat,alpha_fit_ci_json*,
   loss_train_final,loss_train_min,train_loss_first,loss_eval_min*,loss_eval_at_min_step*,eval_steps*,early_stop_reason*,
   grad_norm_mean,grad_norm_std,grad_clip_hit_rate,grad_noise_scale,
   beam_size,temperature,top_p,determinism_flags_json,
   airv_enabled,n_augs,dihedral_mode,airv_vote_entropy,airv_consensus_ratio,
   airv_reverse_map_errors,airv_latency_per_aug_ms,airv_delta_vs_baseline,
   ttt_enabled,ttft_steps,ttft_tokens,ttft_batch_size,ttft_lr,ttft_time_s,ttft_train_loss_delta,ttft_dataset_examples,ttft_checkpoint_mode,
   items_scored,items_solved,items_failed,top1_pass,top2_pass,delta_vs_prev_phase_json,
   ood_panel_loss,ood_offset_vs_indist,seed_variance_est*,
   shape_metadata_json,precision_metadata_json
   ```
   `*` marks optional fields that default to blank when unavailable.

2. **TTFT task CSV** – `${ARC_SCALING_LOG_DIR}/ttft_task_metrics.csv`
   - Required columns: `run_id,phase,task_id,ttft_steps,ttft_tokens,ttft_time_s,train_loss_first,train_loss_last,early_stop,items_solved_after_ttft,airv_vote_entropy_after_ttft,ttft_dataset_examples,ttft_dataset_unique_tokens`.

3. **Phase summaries JSONL** – `${ARC_SCALING_LOG_DIR}/summaries.jsonl`
   - Per-phase compact summary with fields such as `items_solved`, `tokens_total`, `device_hours`, `compute_cmin`, and `frontier_gap_json`.

## 4. Implementation Roadmap

### 4.1 Configuration & Phase Control
- Extend `src/modules/config/env.py` with scaling env toggles and seed helpers.
- Introduce a `scaling` section in `src/modules/config/model_configs/t5gemma_2b.py` that defines phase order, per-phase overrides, and OOD panel parameters. Other models can inherit or extend later.
- Add a small orchestration layer in `src/main.py` that:
  - Builds a `RunContext` (git, hardware, seeds).
  - Iterates the five phases, enabling/disabling TTFT and AIRV as required.
  - Records checkpoint lineage and timings for downstream logging.

### 4.2 Metrics Collector
- Implement `ScalingMetricsCollector` (new module) that:
  - Provides `start_phase(context)` and `finalize_phase(metrics)` entry points.
  - Computes N*, Cmin, Bcrit, Smin/Emin, convergence factor, α fits, and frontier gaps from provided stats.
  - Records OOD panel metrics supplied by the evaluation helper.
  - Writes the CSV, TTFT CSV, and JSONL outputs with consistent schemas.

### 4.3 Training Instrumentation
- **Done:** `distributed_executor.train_distributed` now collects training metrics via `--metrics_output` and forwards them to the scaling collector.
- **In progress:** `training_worker.py` exports batch geometry, runtime, and loss metrics (tokens, steps, device-hours); remaining work: gradient norms, NVML stats.
  - Param counts (total, trainable, embeddings) once per run.
  - Batch geometry, gradient norms, clip hit rate, tokens per step, throughput, and simple FLOP estimates.
  - GPU memory/utilisation via NVML when available (safe fallbacks otherwise).
  - Structured metrics (JSON) for the collector in addition to existing CSV step/overall logs.

### 4.4 Inference, AIRV, TTFT Telemetry
- **Done:** Beam=1 inference phases log decoding knobs; scaling runs skip visualization generation to save time.
- Enhance AIRV pipeline to record augmentation counts, vote entropy, consensus ratios, reverse-map integrity, per-aug latency, and AIRV vs baseline improvements.
- **Done:** TTFT-only phase populates per-task rows (counts & losses); outstanding work: solved counts and vote entropy deltas.

### 4.5 Compute Scaling Metrics & Fits
- ✅ `training_worker.py` now emits `compute_c_raw`, `compute_cmin`, `Bcrit_estimate`, `Smin_estimate`, `Emin_estimate`, `convergence_factor`, and `grad_noise_scale` (derived from gradient-norm variance).
- ⏳ Follow-up: refine `Bcrit` via explicit gradient-noise probes, surface per-phase FLOP components, and fit α exponents/frontier gaps once multiple runs accrue.

### 4.6 Dataset & OOD Metadata
- Extend dataset generation to return mixture metadata (counts, unique tokens, dedup ratio, epochs over unique tokens).
- **Done:** OOD evaluation helper consumes the fixed panel resource when available, runs inference per phase, and logs `ood_panel_loss` and offsets.

### 4.7 Seed Variance (Optional)
- Allow an optional short variance probe (repeat inference with alternate seeds) and log variance estimates. Disabled by default to conserve compute.

### 4.8 Infrastructure & Documentation
- Update SkyPilot specs to create `${ARC_SCALING_LOG_DIR}` and document NVML fallback handling.
- Refresh `docs/scaling_paper.md` and top-level docs to point to the new outputs and OOD evaluation helper.
- Keep instructions concise, referencing this plan for implementation details.

## 5. Dependencies & Open Questions
- Confirm NVML/energy access; otherwise document missing data handling.
- Define gradient-noise probe cadence (e.g., every ~1k steps) and make it configurable.
- Finalise storage format for the OOD panel resource under `data/ood_panel/` (JSON/CSV) and implementation scope for the helper.
- Decide retention window for α exponent fits (rolling history vs per-run).

## 6. Validation Strategy
- Local smoke test on toy data to verify artefact schemas (no OOD panel required).
- Regression test with scaling disabled to ensure legacy behaviour.
- Full five-phase dry run on `t5gemma_2b` with small budgets to validate orchestration and metric capture.
- Unit tests for compute estimators, CSV writers, and OOD helper integration.

## 7. SkyPilot Launch Recipes
- **Example config:** `skypilot/arc_t5gemma_pretrain_test.yaml` keeps the scaling pipeline accessible on a single B200 GPU and mirrors the production setup (repo mount, NFS volumes, wheel discovery). Key fields:
  ```yaml
  # skypilot/arc_t5gemma_pretrain_test.yaml
  resources:
    accelerators: B200:1
  envs:
    TEST_MODE: "true"
    ARC_DATA_PATH: "./data/arc-agi-1-5_challenges.json"
  run: |
    export MODEL_CONFIG_MODULES=t5gemma_2b
    export GLOBAL_TTT_ENABLED=True
    python -m src.main
  ```
  Use the full YAML for the NFS mounts and Hugging Face token discovery shared with the main pretrain job.
- **Launch (SkyPilot jobs API):**
  ```bash
  cd ~/arc2025solution
  export HF_TOKEN=hf_xxx  # or set HUGGINGFACE_TOKEN / HUGGINGFACE_HUB_TOKEN
  sky jobs launch -n arc-t5gemma-pretrain-test -y \
    skypilot/arc_t5gemma_pretrain_test.yaml
  ```
  Track progress with `sky jobs logs -n arc-t5gemma-pretrain-test --follow` and `sky jobs status`. Cancel via `sky jobs cancel -n arc-t5gemma-pretrain-test` if required.
- **Retrieve artefacts:** scaling metrics are staged automatically into `~/sky_logs/<SKYPILOT_TASK_ID>/scaling/` and `~/sky_logs/<run_id>_scaling/`. After the job finishes:
  1. Identify the job: `sky jobs queue --verbose | grep arc-t5gemma-pretrain-test` to grab the `JOB_ID` and `${SKYPILOT_TASK_ID}` (e.g. `sky-managed-2025-..._202-0`).
  2. Sync the bundle locally: `sky jobs logs <JOB_ID> --sync-down --no-follow` (writes under `~/sky_logs/managed_jobs/~/sky_logs/`).
  3. Use `arc-scale harvest <label>` (or `arc-scale harvest <JOB_ID>`) to copy the synced `scaling/` folder and `run.log` into `artifacts/scaling_runs/...` for further processing.
  4. Checkpoints still live on `/mnt/checkpoints`; launch a follow-up managed job or manual copy if you need those weights locally.

---
For scaling-law background and formulas, see `docs/scaling_paper.md` and the reference PDFs in `docs/pdfs/` (`Scaling_Laws_NLP_2001.08361v1.pdf`, `bathwater_2506.14276v1.pdf`).

## 12. Current Status
- 2025-09-29 00:46:10Z: test – phases [pretrain, zero_shot, airv_only, ttft_only, ttft_airv], tokens_total≈1043168.00 (test)
- 2025-09-28 10:53:43Z: 500k 100k 5k 2b 2b – phases [zero_shot, airv_only, ttft_only, ttft_airv], tokens_total≈396111266.00
- 2025-09-24 14:23:42Z: run_20250924_130653_test – phases [pretrain, zero_shot, airv_only, ttft_airv], tokens_total≈315000000.00 (sample fixture (harvest blocked))
