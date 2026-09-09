# Uno compatibility note: NVARC Qwen3 4B step 93000

**Status, updated after the September 8 profile:** diagnostic runtime, GPU
canary and one-task normal-TTT profile completed. Both query outputs and all
eight decoding batches were produced without fallback or runtime error;
solutions were not opened. Whole-process time was 702.285 seconds, including
312.984 seconds decoding (prefill plus DFS), 217.232 seconds training and
37.997 seconds rescoring. See [the completed timing report](nvarc93k_stage_profile_completed_20260908.md).
This is not an Uno speedup or an accuracy result. The original source-only
audit below remains useful for compatibility; its earlier pending-state
descriptions are superseded by this completion evidence.

## Evidence and verdict

The NVARC checkpoint is a genuine `model_type=qwen3` model and its tensor shape is representable by Uno's native Qwen3 inference class: 36 full-attention layers, hidden size 2560, intermediate size 9728, 32 attention heads, 8 KV heads, head dimension 128, BF16, and vocabulary size 16. This is only a runtime shape match. It is **not** a ready Uno diffusion model.

The blockers are model-contract and token-contract blockers:

1. Uno's training validator requires `prepare_for_bd_training`, `model`, `lm_head`, `modify_padded_position_ids_2d`, `calculate_token_nums`, and `config.block_size` (`training/modeling.py:15-26`). Stock `Qwen3ForCausalLM` from the NVARC export does not provide this SDAR/Uno interface. A Qwen3-specific Uno model class or an explicitly tested adapter layer is required.
2. The pinned Uno training entry point is for `s-sahoo/uno-qwen3-8B` revision `b8a7577b...`, and the repository publishes Qwen3-8B, 8B, and 1B Uno weights, with no 4B adapter (`README.md:46-58,126-132`; `training/constants.py:11-12`). The released 8B adapter cannot be reused: layer/projection dimensions and output vocabulary are different.
3. The NVARC tokenizer has IDs 0-12 plus special IDs 13=`<|endoftext|>`, 14=`<|im_start|>`, 15=`<|im_end|>`; there is no `<|MASK|>` or `mask_token_id`. Uno's mask noise mode requires an in-vocabulary mask ID (`sampling_params.py:42-50`; `model_tokens.py:98-118,138-153`). Do not silently reuse 13, which is NVARC padding/end-of-text. Uniform noise can use a vocabulary boundary in the Uno code, but that is a new explicit noise/data contract, not evidence that NVARC already has a diffusion mask. A tokenization/configuration decision must precede training.
4. Uno has no OpenAI-compatible service or native NVARC TTT integration in this pinned tree. A practical trial would need an offline Nano-vLLM path or a separately implemented adapter/bridge; a normal NVARC HTTP server is not an Uno runtime proof.

The pinned source is git HEAD `b1cb7af9eda01342cc4e861ec2b135acf810c6d7` under `/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source`. Its `nano_vllm_uno/engine/model_runner.py:102-115` dispatches `qwen3` to the native Qwen3 class and can attach a gated LoRA. `config.py:85-138` allows FA2/FA3/FA4, but tree verification rejects FA2; linear decoding is the realistic local-3090 first path. `generation.py:85-123` already reports elapsed time, output tokens, forwards, accepts, and tokens/forward; `model_runner.py:428-506` has opt-in per-forward CUDA timing.

The NVARC config is `/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle/config.json`, SHA-256 `932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0`. The exact notebook is `notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb`, SHA-256 `b788a276c5e85a036bd675ae427d782dfd21db957f8ef6a5f84960067f607c19`.

## What the existing NVARC timings do and do not show

The effective final notebook settings are: 1320 seconds per TTT key, 8192 maximum sequence length, one task per group, 32 training augmentations (`8 * TRAIN_AUG_PERMUTE_N` with the final value 4), 16 inference prompts per test item, and 8 rescoring prompts per candidate with `KGMON_RESCORING_MODE="both"` (cell 2; `process_group` in cell 5). `inference_turbo_dfs` has an inner 540-second decode loop (`cell 5`, source line around 991 in the notebook JSON), while the 1320-second group clock includes adapter reset, TTT, inference, and rescoring.

There is no executed output in the current notebook. Historical receipts are useful only as aggregate engineering evidence and use an earlier notebook hash (`adf0ba...`): the exact one-task 3090 smoke completed in 426.33 seconds, and the three-task train-augmentation-32 baseline completed in 639.33 seconds. The train-augmentation-16 comparison finished in 497.86 seconds but had only 4/5 result keys and was rejected as incomplete. None records separate `trainer.train()` from decode or rescoring, so these numbers cannot establish that decode, rather than TTT or rescoring, is the bottleneck.

The first useful measurement is a paired stage-timing run. Persist `trainer.train()`'s `train_runtime`, a timer around each `inference_turbo_dfs` batch, and a timer around `compute_model_aug_scores`, along with prompt/output token counts. Uno's own generation/decoder timing fields are suitable for the later diffusion-vs-AR comparison, but no Uno timing was run in this audit.

That instrumentation is prepared in the derived-only script `/home/jcole75/arc2026/scripts/instrument_nvarc_notebook_timing_20260908.py`. It generated `/home/jcole75/arc2026/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/qwen-4b-step93000-timing.ipynb` from the current notebook without importing the solver or loading a model. The manifest is `derived_nvarc_timing/TIMING_MANIFEST.json`; the derived solver cell passes Python AST validation. Each group will atomically write only timing metadata (`ttt_seconds`, trainer-reported runtime, decode seconds/batch count, rescoring seconds/call count, and clocks), with no grids, query outputs, or solutions. Both the instrumentation and the manifest record GPU/model execution as false.

## NVARC search semantics are a separate integration requirement

The current notebook does not simply sample an autoregressive completion. `turbo_dfs` enumerates token branches whose cumulative negative log likelihood stays below `max_score`, explores them in score order, and retains completed suffixes. `calc_scores` then scores complete candidate grids with teacher-forced model calls across augmentations. This is source-verified in the current notebook; no model or query-label run was needed.

Uno preserving the AR sampling distribution therefore does **not** by itself preserve NVARC's candidate set, branch exploration order, or selected top two. A replacement sampler would be a changed solving method requiring a fresh quality comparison. For example, threshold enumeration can retain two eligible branches while a distribution-correct sample returns only one; sampling exactness does not imply search equivalence.

A faithful acceleration needs to retain verified branch probabilities and the remaining DFS frontier, with correct KV rollback when changing branches. Before claiming unchanged quality, compare candidate sets and scores on small synthetic probability trees without a cutoff, then compare final selected grids under matched budgets. Rescoring already uses full-sequence teacher forcing and is not automatically accelerated by generating diffusion drafts. The stage timing profile is still necessary to measure the part of total runtime this work could affect. Evidence: `eval_out/uno_nvarc_qwen3_4b_step93000_20260908/DECODER_CONTRACT_AUDIT.json`.

## TTT and exactness condition

Uno's claim is losslessness relative to the target AR distribution. The draft and verifier do **not** need to have the same distribution: the draft is the proposal distribution `q`, and the verifier is the target `p`. In the pinned implementation, `_sparse_verify_tensors` computes the acceptance ratio `p(spec)/q(spec)` and the rejection correction `max(p-q, 0)` (`nano_vllm_uno/engine/two_pass_decoding.py:57-97`); the fused path consumes clean/target and draft logits separately (`fused_verify_kernel.py:55-98`).

For NVARC TTT, the required condition is that `p` is the current post-TTT AR model and that `q` is the actual distribution which produced the proposal tokens and is supplied to verification. A stale diffusion adapter changes `q` and can reduce acceptance/throughput, but does not by itself invalidate exactness if the ratio and correction are computed from that same `q` and current `p`. The conservative efficiency design is to carry the post-TTT base into both paths, with the diffusion LoRA gated to noise rows as the Uno decoder already does (`two_pass_decoding.py:273-281`); that is a sufficient integration choice for a stable proposal, not a mathematical requirement that `p=q`.

The integration is still unproven. It would be invalid to use stale verifier logits, to sample from one draft state while reporting another `q`, to apply TTT only to an untracked branch, or to change top-k/top-p filtering without using the corresponding filtered `p` and `q`. The safe validation sequence is:

- train/reset the task adapter before both AR control and Uno inference;
- use the post-TTT base for the verifier and, preferably, for the draft base as well, while keeping the Uno diffusion update gated to its intended noise rows; this improves proposal acceptance but is not a requirement that `p` and `q` coincide;
- keep tokenizer, embeddings, `lm_head`, and vocabulary fixed; and
- compare deterministic post-TTT AR output against Uno with an exact token/distribution audit before measuring speed.

If the diffusion adapter was trained for a pre-TTT base and remains stale while the target is post-TTT, `q != p` is allowed by the correction scheme but acceptance may fall. Exactness still requires the recorded `q` to be the distribution that actually generated each proposal and the verifier `p` to be current; using stale logits or mismatched proposal metadata would invalidate the audit. NVARC's existing LoRA targets exclude embeddings and `lm_head`, which helps preserve shape, but does not prove compatibility with a new Uno adapter.

## Data requirement

The released Uno curriculum is a reference recipe, not a proven 4B minimum: 1.2M OpenThoughts rows, 14.7456B tokens, global batch 128, sequence length 4096, and block sizes 2/4/6/8/12/16 (`README.md:149-180`; `training/constants.py:13-24`; `training/configs/uno_3epoch_curriculum.yaml`). The source does not specify a minimum corpus for a new 4B adapter.

A label-safe sequence should therefore be staged rather than claiming a numeric minimum:

1. CPU/unit validation of a new Uno-prepared Qwen3-4B class, explicit uniform/mask semantics, and `B=2` lossless synthetic verification.
2. A tiny training-only adapter smoke with held-out training pairs; this establishes wiring only, not useful acceptance or quality.
3. A domain adapter experiment using only ARC training pairs and a training-only held-out split, covering at least the intended block sizes (or explicitly naming a single-block pilot). Public query inputs may be used for inference timing, but query outputs must remain host-side and unavailable to training or adapter selection.
4. Only after exactness passes, compare AR versus Uno on a fixed 2–3-task prompt-only public panel with the same post-TTT state, prompt formatting, seed, output budget, and model weights.

## Local 3090 profile status and prepared command

The historical receipt is not an exact-recovery claim. A separately identified
diagnostic reconstruction is installed at
`work/runtime/nvarc93k-kaggle2025-py311`; CPU provenance validation, the
model-free GPU canary and the one-task profile have passed. The checkout `.venv`
remains excluded because it has drifted versions (including Transformers 5.5.0
and Unsloth 2026.4.2). The future diagnostic recipe pins
`torchao==0.13.0`; `torchao==0.18` was observed to fail before model load
against Torch 2.8 (`ScalingType` is absent). The validation and profile
controller write receipts outside the runtime tree and preserve
`historical_match=false`.

The command below is the original prepared recipe. The successful execution used the short-IPC wrapper and fresh `_shortipc` output/extraction paths, as recorded in `NVARC_STAGE_PROFILE_FINAL.json`; do not rerun this historical command against existing output paths. The modern notebook does not read `NVARC_TTT_MODE`, so setting that variable would not disable training; the earlier proposed no-TTT command was invalid and was never executed. The profile retains normal TTT and separates its measured duration from decode and rescoring. `--no-score` prevents opening solutions. The panel contains challenge training pairs and query inputs only. The derived timing notebook emits the stage timing records.

```bash
repo=/home/jcole75/arc2026
model=/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle
panel=$repo/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/challenges.json
out=/media/jcole75/8T/arc2026-runs/uno_nvarc_qwen3_4b_stage_profile_20260908
runtime=$repo/work/runtime/nvarc93k-kaggle2025-py311
timing_notebook=$repo/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/qwen-4b-step93000-timing.ipynb
CUDA_VISIBLE_DEVICES=0 \
  TRITON_PTXAS_PATH=$runtime/venv/lib/python3.11/site-packages/triton/backends/nvidia/bin/ptxas \
  $runtime/venv/bin/python -u $repo/scripts/run_nvarc_notebook_local.py \
    --notebook $timing_notebook \
    --extract-dir $out.extract \
    --data-path $panel \
    --task-ids 8e5c0c38 --max-tasks 1 \
    --model-path $model \
    --output-dir $out \
    --no-score --end-seconds 1800
```

The post-install controller should be invoked with the successful installer or
repair unit, for example
`--unit arc-nvarc93k-runtime-repair-einops-20260908.service` (or its successor).
Do not pass a profile-stage unit as the installer gate; the controller waits
for the unit to finish before validation and dispatch.

This profile is a runtime diagnostic, not an Uno result or a score. If the one-task pipeline completes correctly, expand to the fixed first three panel tasks with explicit `--max-tasks 3`; the runner default is two and must not silently define the panel. `--decode-only` bypasses the worker/model path and cannot substitute for a decode-only model profile. Budget exhaustion must be reported as censored; a process exit alone does not prove full query coverage.

## Prioritized decision

The one-task timing profile is complete: decoding occupied 44.6% of startup-inclusive wall time. Expand the fixed timing sample and qualify speculative search correctness before investing in a new 4B adapter. In parallel, the released Uno 8B trial will test local engine feasibility after its weights finish downloading. A NVARC adaptation needs explicit noise/token semantics and a matched full-pipeline comparison. No current evidence supports reusing the released 8B adapter, claiming a 4B speedup, or attributing the existing 1320-second NVARC clock to decode alone.

### Reproduction inputs

- NVARC config: `/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle/config.json`
- NVARC notebook: `/home/jcole75/arc2026/notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb`
- Local runner: `/home/jcole75/arc2026/scripts/run_nvarc_notebook_local.py`
- Derived timing instrument: `/home/jcole75/arc2026/scripts/instrument_nvarc_notebook_timing_20260908.py`
- Timing manifest: `/home/jcole75/arc2026/eval_out/uno_nvarc_qwen3_4b_step93000_20260908/derived_nvarc_timing/TIMING_MANIFEST.json`
- Historical timing receipts: `docs/experiments/nvarc93k_exact_kaggle_runtime_positive3_local3090_20260901.json`, `docs/experiments/nvarc93k_trainaug16_positive3_local3090_result_20260901.json`
- Uno source receipt: `/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/SOURCE_RECEIPT.json`

The prepared launch omits the runner clean flag because run_nvarc_notebook_local
extracts notebook sources before applying that destructive output cleanup. Use a
fresh output directory and a separate extract directory for each run; the
post-install controller enforces both paths before dispatch. Its controller
receipt records process-inclusive startup and completion wall time, while the
runner summary must independently prove no-score and full query coverage.
