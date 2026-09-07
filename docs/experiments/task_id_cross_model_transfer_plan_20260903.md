# Task-ID groupwise TTT cross-model transfer

Status: staged after a verified NVARC Qwen 2B confirmation; no cross-model GPU
run has started. The active GH200 NVARC continuation retains priority.

## Triggering evidence

On untouched `task_31` through `task_40`, the NVARC Qwen 2B shared-task-ID
recipe matched the independently selected 128-step no-ID arm at 1/10 exact
(both solved `task_40`), improved macro best-attempt cell accuracy from 50.13%
to 64.30%, and reduced TTT time from 975.85 to 482.94 seconds (2.02x). The ID
arm used 64 LoRA updates and only eight prompt-row updates. Both AIRV128
submissions finalized before host-side scoring, and independent verification
confirmed that the task rows were fresh and zero initialized.

This is sufficient to transfer the hypothesis to other model families. It is
not yet evidence that task IDs increase exact solve count or that one Qwen LR
and horizon should be copied to unrelated architectures.

The subsequent group-30 frontier strengthens the compute-transfer case. On
tasks1--30, the selected 64-update factorized task/view-ID arm matched the best
128-update no-ID arm at 6/30 exact while reducing TTT from 2,105.27 to 1,053.53
seconds (49.96%) and end-to-end time from 3,106.06 to 2,068.59 seconds
(33.40%). Macro cell accuracy was 56.89% versus 58.34%. Factorized ID solved
task24 in place of no-ID's task30, giving a 7/30 union. This satisfies the
promotion rule for mechanism transfer: exact count is preserved with a
material TTT reduction and one complementary solve. The verified receipt
SHA-256 is
`8b1713b7321767b807580b9f3b675dad3fd1b903a99ad181eb08673c7ce46c54`.
It does not justify copying the Qwen LR verbatim to another architecture.

## Candidate lineages already on NFS

- CodeT5-large:
  `/lambda/nfs/east-3/arc2026-drm/models/codet5_large_20260815`
  (2,587,161,285-byte PyTorch weight file). Existing thin 800-step task-local
  TTT on nine bank misses scored 0/9 and is not a promoted recipe; the new test
  must use a matched groupwise LoRA/input-only implementation.
- NVARC Qwen 4B:
  `/lambda/nfs/east-3/arc2026-nvarc-nemo-qwen4b/hf_exports/qwen3_4b_nemo_fast_step93000_20260714_hf`
  (two BF16 safetensor shards totaling 7,267,233,496 bytes). The index records
  3,633,593,856 parameters, 399 tensors, and 7,267,187,712 bytes of tensor
  payload. The exported configuration is `Qwen3ForCausalLM`, hidden size 2,560,
  36 layers, 32 attention heads, eight KV heads, vocabulary size 16, BF16,
  maximum position length 262,144, and untied embeddings. Its conversion
  receipt identifies NeMo step 93,000 as the source and Transformers 4.53.3 as
  the export environment. Small provenance-file SHA-256 values are:
  `config.json` `932e9430395ba3eea4087cba1769241bc7d0dc8d574846862d6983659456a2d0`
  and `model.safetensors.index.json`
  `d2d5b2bffaf2fd27bad4452dfb4d4df80c56a4a77f1ac9c40fdd634845680cd4`.
  The 7.27 GB shards have deliberately not been rehashed while the
  active GH200 run is saturating the GPU and using NFS. Hash them before the
  Qwen 4B pilot begins. This is the closest transfer to the verified Qwen 2B
  mechanism and should be tested first once the occupied GH200 is available.
  The machine-readable staging receipt is
  `docs/experiments/nvarc_qwen4b_taskid_pilot_staging_20260903.json`; it binds
  all small-file hashes and records the two deliberately pending shard hashes.
  Its current SHA-256 is
  `ba0487f893e1d4476e80d55dfbf2ff083961794ff7b38e2866c61a5454ead4b6`.
- T5Gemma2 1B long-mix candidate:
  `/lambda/nfs/east-3/arc2026-t5gemma-longmix/models/pretrained/t5gemma2_1b_longmix_2048_from_3072chunk13_20260624/chunk_0123`.
  This is the historical best standalone holdout30 checkpoint. A separate
  chunk-129 merged copy exists, but it is not substituted without a matched
  score/provenance check.
- DRM W1280 support-free ablation candidate: the edit+elastic lineage is present at
  `/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w1280_second_epoch_edit_elastic_from1800k_to3200k_20260820`.
  Its atomic `latest_checkpoint.json` points to step 2,175,000, and the durable
  493,575,719-byte checkpoint is the file `step_2175000`, SHA-256
  `43be2f23c932ad41ece93f1efa05efebc9dd06ac578a172bc8855aadd105164d`.
  The earlier 2,075,000 checkpoint remains alongside it. No W1280 trainer is
  live. The historical stop receipt is retained as an operational stop even
  though a narrow current scan did not find the formerly reported marker at
  the checkpoint root, staged repository, or `/home/ubuntu`; this research may
  evaluate the durable checkpoint but will not restart its pretraining.

No model is to be copied onto the workstation root filesystem. Reuse the NFS
copies on GH200, or place any intentionally cached local copy on approved large
storage only after a capacity and ownership check.

Machine-readable small-file metadata and deferred-large-hash state for
CodeT5-large, T5Gemma chunk 123 plus its resolved base snapshot, and DRM W1280
are recorded in
`docs/experiments/task_id_cross_model_staging_20260903.json`. This inventory was
created using metadata-sized NFS reads while Qwen2B training remained active;
it does not claim that the deferred CodeT5, T5Gemma base, or T5Gemma adapter
weight hashes have been independently recomputed. The inventory SHA-256 is
`df6778d54299cce441d90d04b45f265317c5e7bf9eb37ea6ee73b93c39e96ee0`;
it now also hash-binds the tested CodeT5 implementation and records that the
large model manifest remains a mandatory pre-run gate.

### Staging ledger

- 2026-09-03: a bandwidth-limited Qwen 4B cache attempt targeted approved
  large storage at
  `/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_nemo_fast_step93000_20260714_hf`.
  The transfer sustained only about 1 MB/s while GH200 training was active, so
  the owned `rsync` was stopped rather than leaving hours of competing NFS
  traffic. The resumable cache contains checkpoint metadata and 67,534,848
  bytes of the first safetensor shard (65 MiB on disk); it is **not** a usable
  checkpoint or a completed staging result. No transfer process remains, the
  canonical NFS checkpoint was not modified, and future Qwen 4B work should
  load directly from NFS on GH200 unless a later capacity window justifies
  resuming this cache.
- 2026-09-04: GH200 B was assigned the first Qwen 4B transfer pilot while the
  2B continuation remained isolated on GH200 A. Before GPU allocation it
  generated and reverified a complete 11-file manifest for the canonical
  step-93,000 NFS export. The prediction-first tasks31--40 pilot compares
  matched 64-update group-10 LoRA arms, with the ID arm limited to eight fresh
  factorized task-row updates; both use four training views and AIRV128 at
  decode batch 32. Holdout30 and its labels are not inputs. Service
  `arc-nvarc-qwen4b-taskid-dev10-pilot-20260904.service` entered its no-ID arm
  at 100% utilization with 17,495/97,871 MiB allocated and zero restarts.
  Runner and GH200 compatibility-wrapper SHA-256 values are
  `7fb7093e16617103ba30e7c9f98f3b8431da33026a2618bc7fb2c4bc08609463`
  and `0b166554acc0da9699bf11e00db865c1964b3ef5d0f7115c7faf1ab838e22499`.
- The first Qwen 4B pilot subsequently froze both prediction arms. At matched
  64 LoRA updates, no-ID and fresh factorized IDs each solved 1/10 (`task_40`).
  Fresh IDs improved macro best-attempt cell accuracy from 64.2982% to
  65.0825%. TTT time was effectively equal (188.28 versus 188.66 seconds),
  while observed AIRV128 decode was 861.01 versus 768.81 seconds; the latter
  is treated as a timing observation, not yet a causal ID-memory benefit.
  Submission hashes are
  `5f0bdbdd0542ede31e2a21119151f54cc87b413a65f71be59fa117e521c996a7`
  and `56c1e73fef0aa1e5810eb4db7ed0af592eae530fbb9d0fc5f750ff1c028ee814`.
  Because this matched-step point does not test independently optimal
  horizons, a prediction-first follow-up immediately launched no-ID at 128
  updates against fresh IDs at 32 LoRA/eight prompt updates, retaining the
  same tasks31--40 panel and AIRV128. Its runner SHA-256 is
  `1e881ce91ccb3f12e7771dc970aaa16e7137e609bb59efe1a7c6370692c29f12`.
- The follow-up bracket clarified the 4B result. No-ID at 128 updates remained
  1/10 (`task_40`) and improved macro cell accuracy to 65.5727%, at 375.66
  seconds of TTT. Fresh IDs at only 32 LoRA/eight prompt updates fell to 0/10
  and 62.3374%, at 94.97 seconds of TTT. Across the complete four-point pilot,
  the useful comparison is therefore no-ID/128 versus fresh-ID/64: both solve
  `task_40`, cell accuracy is 65.57% versus 65.08%, and fresh-ID/64 halves TTT
  time to 188.66 seconds. This is a real speed-preserving transfer signal, but
  not evidence of competition-level solve quality; pushing below 64 LoRA
  updates loses the only exact solve.

## Common experimental contract

The development panel is the already-opened tasks31--40 panel so this transfer
does not consume another label-safe confirmation set. A promoted recipe is
then frozen and evaluated on a challenge-only mechanically selected disjoint
panel, followed by the common holdout30/private-safe path.

For each model:

1. Establish its own no-ID LR and total-update horizon. Do not compare an
   under-trained no-ID arm with an independently tuned ID arm.
2. Use one shared adapter per task group and exactly one support example from
   each task per global update. Record the exact pair/view stream.
3. Give every task a fresh zero-initialized task row. Every support pair and
   augmentation of that task shares the row. Augmentation identity is never
   folded into the task row.
4. Treat a separate task/view residual as an ablation, not as the default.
   Its rows must also be fresh and local to the evaluation.
5. Train the task row for a short independently swept horizon while the shared
   adapter may continue longer. Compare at least 4, 8, and 16 ID updates near
   the selected adapter horizon.
6. The input-only arms expose only the current board to the model. Support
   outputs are legal TTT targets but never visible test labels. For model
   families whose established inference prompt includes demonstrations, retain
   a native-prompt reference as a separate accuracy baseline.
7. Use AIRV128 for every score used to promote or reject a recipe. Small-view
   generation may diagnose parser/runtime failures but is not a quality result.
8. Measure exact tasks, macro best-attempt cell accuracy, solved-task identity,
   TTT wall time, decode wall time, examples/s, peak allocated/reserved VRAM,
   trainable parameter count, and submission hashes.
9. Predictions for every compared arm finalize before a separate analyzer
   receives solutions. A verifier independently recomputes scores and checks
   fresh IDs, hashes, stream accounting, and the selection receipt.

## Architecture-specific injection points

### NVARC Qwen 4B

Reuse the verified Qwen 2B additive first-attended-token soft prompt and LoRA
path. Begin with a memory-only batch frontier because BF16 4B group-10 TTT may
need a smaller physical group or quantized frozen base. Sweep model LR and ID
LR independently; Qwen 2B values are starting probes, not defaults.

The underlying frozen evaluator's original receipt schema names Qwen 2B even
though its implementation uses generic Hugging Face Qwen loading. It must not
be edited while the bound 2B frontier is active. Cross-model pilots instead
use `scripts/nvarc_qwen_generic_groupwise_task_id_ttt.py`, a thin entry point
that changes only the receipt schema to the model-neutral v2 name and imports
the frozen evaluator as a hash-bound dependency. The outer Qwen 4B
preregistration must still bind the canonical model metadata and both full
safetensor hashes before execution.

### CodeT5-large and T5Gemma

Add the task vector to the first non-padding encoder embedding through
`inputs_embeds`; leave decoder labels and output embeddings unchanged. The
zero-row forward must exactly match the no-ID logits. Use LoRA or the model's
existing adapter mechanism so a groupwise comparison does not pay for full
model fine-tuning. Retain the established tokenizer and untied/tied embedding
contracts of each checkpoint.

Source tracing of `scripts/run_codet5_large_holdout_ttt.py` confirms that it is
not itself a valid input-only baseline for this transfer. Its TTT prompts use
leave-one-out support pairs, it optimizes every model parameter, and its
inference prompts include demonstrations. The new groupwise runner may reuse
only its established augmentation, grid serialization/parser, inverse-decode,
and untied-embedding loader behavior. It must replace the prompt builder with
current-board-only encoder text, apply LoRA rather than full-model AdamW, and
inject the task residual through encoder `inputs_embeds`. The legacy
support-prompt path remains a separately named accuracy reference.

The architecture-neutral conditioning primitive is now implemented in
`scripts/seq2seq_groupwise_task_id.py` (SHA-256
`e2477dd231b3818fbb2acdc5f6fb6b24ea4038cea902901f0aa1b4ab6bfc1c66`).
It provides zero-initialized `shared`, `factorized`, and `flat` task/view
tables indexed by `task * views + view`; it adds the selected residual to the
first attended encoder token without changing sequence length, positions, or
decoder state. It rejects rank, dtype, range, shape, and empty-attention
violations before model execution. The model helper uses
`get_input_embeddings()` rather than assuming a T5-specific attribute, so the
same injection contract can be used for CodeT5 and T5Gemma while retaining
their own tokenizer, adapter, and output-head behavior.

Focused tests in `tests/test_seq2seq_groupwise_task_id.py` (SHA-256
`3c379f1f9c107a1b5a78031bddf7270710ef7bae95a591a76835982a171933b5`)
pass 11/11. They prove bit-exact identity at zero initialization, correct
first-token selection with right and left padding, task/view decomposition,
selected-row gradients, mode-specific trainability, invalid-ID rejection,
shape guards, and preservation of base embedding gradients. Ruff also passes.
This freezes the conditioning boundary; the still-pending model runners must
add provenance, prompt-only prediction, LoRA target selection, decoding, and
receipts around it rather than reimplementing the residual math.

The first model-specific implementation is now staged as
`scripts/run_codet5_large_groupwise_task_id_ttt.py` (SHA-256
`afcfc8920a83fedb4ea8816084e6a45425f875217f99421abf6c0d0c31990d42`).
It rejects test outputs through the existing challenge-only loader and has no
solutions argument; it also removes the three recognized solution-path
environment variables before reading challenges. Both no-ID and ID arms use the identical encoder
`inputs_embeds` path; the only ID-arm difference is the fresh residual. TTT
materializes every visible support pair as input-board-only source text and
its output board as the decoder target, grouping tasks in fixed input order.
AIRV applies the same deterministic task/view ID to all pairs from a task/view
and inverse-decodes predictions before voting. Submissions are sealed with a
null score before any external label-side analysis.

Checkpoint metadata and a meta-device state-dict inspection, neither of which
loaded weights onto the GH200 GPU, confirmed a standard
`T5ForConditionalGeneration`: `d_model=1024`, 24 encoder layers, 16 decoder
layers, 16 heads, gated-GELU `d_ff=2816`, vocabulary 32,100, and untied word
embeddings. The weights contain 448 float32 tensors. The matched LoRA target
suffixes are frozen as `q,k,v,o,wi_0,wi_1,wo`, covering encoder attention,
decoder self/cross attention, and feed-forward projections without adapting
the embeddings or untied LM head.

The model-specific test file
`tests/test_run_codet5_large_groupwise_task_id_ttt.py` (SHA-256
`e2e3c3970ca2de7f830cdc365490bf3e57f473a727ac284381eaa9035c7e04f3`)
adds seven checks. Together with the generic primitive, 18/18 focused tests pass.
The strongest test instantiates a tiny real Hugging Face T5 plus PEFT LoRA,
proves bit-exact no-ID versus zero-ID logits through `inputs_embeds`, propagates
loss gradients into the fresh task rows, and successfully calls
`generate(inputs_embeds=...)`. The staged runner is not yet an accuracy result;
its first real checkpoint batch/LR smoke remains gated behind the active Qwen
2B work.

The runner now requires a complete model-directory manifest rather than only
a model path. `scripts/model_artifact_manifest.py` (SHA-256
`ab7671c418e859ebc1691051e6a3e572166e65832ee286e4ae02f3f66ce1afcf`)
recursively enumerates every regular model file, records its byte count and
SHA-256, and later rejects a wrong root, unsafe relative path, missing or
unlisted file, size change, content change, incomplete hash, or absent required
CodeT5 artifact. The CodeT5 receipt copies the verified file map and binds the
manifest's own hash before loading the checkpoint. Four focused manifest tests
in `tests/test_model_artifact_manifest.py` (SHA-256
`d0a20bfed14ffcceb7a62443feca0d17b64cd103fd5004942c363c9d77db46c8`)
raise the combined generic/CodeT5 gate to 22/22 passing tests. The 2.587 GB
weight hash remains deliberately deferred until the active Qwen job releases
the GH200, matching the existing NFS-contention policy; the pilot cannot start
without creating and re-verifying it.

The runner's final receipt now includes ordered group/task records, optimizer
steps, physical batch and materialized-example totals, task/view/pair stream
counts, TTT and decode timing/peak memory, requested and valid AIRV attempts,
and SHA-256 digests of raw generated token sequences. Result and config both
bind the challenge, model manifest, and submission, and both retain explicit
null score state. The companion prediction-only verifier is
`scripts/audit_codet5_groupwise_prediction_only.py` (SHA-256
`5aefae80f6f147db7f98f2d7a844221207a02ad20390396cd34ed7db6f56f0cf`).
It accepts no solution path, rehashes the complete model directory, rejects
any challenge test label or prior score, validates all submission grids and
coverage, and independently recomputes the training/decode accounting before
writing an audit receipt. Positive and scored/mutated negative controls are in
`tests/test_audit_codet5_groupwise_prediction_only.py` (SHA-256
`b22bf40f4207610206a9794a10c3c07aa75ada038a10d1698e3f6d51385a7f75`).
The runner also snapshots all eight transitive source files into each fresh run
directory and the auditor requires an exact snapshot file set, byte counts,
and hashes; stale run-directory reuse fails closed. The full staged CodeT5 gate
now passes 25/25 focused tests plus Ruff and Python
compilation. This still denotes implementation readiness, not a completed
checkpoint experiment.

### Support-free DRM W1280

The query remains the input board only. TTT examples are support input boards
with their output boards as targets. Source/config tracing found an important
qualification: the resolved step-2.175M checkpoint was trained with
`support_context: true`, `puzzle_emb_ndim: 0`, `puzzle_emb_len: 16`, and hidden
size 1,280. Its normal `encode_task` path therefore obtains a vector from the
support-set encoder and prepends that vector plus 15 zero prefix tokens. It is
not intrinsically a support-free checkpoint.

The support-free ablation must consequently be explicit rather than inferred
from the checkpoint name: no support tensors may reach `encode_task`, and the
baseline must follow the same no-support embedding path as the ID arm. The
lowest-risk zero-parity ID injection is an additive residual on the first
non-padding grid-token embedding immediately after `_embed_inputs` and before
the recurrent block. A zero task row then leaves sequence length, positions,
and logits unchanged, unlike introducing a new 16-token zero prefix. Every
AIRV view shares the fresh task row; a separate fresh task/view residual is an
ablation. First compare batch-1 task-local no ID with groupwise no ID and
groupwise ID under matched materialized examples and optimizer updates. Retain
the checkpoint's support-conditioned native path as a distinct accuracy
reference, not as the support-free control.

## Promotion and ensemble rule

A model-specific ID recipe is promoted when it either preserves the no-ID
exact-task set while materially reducing TTT cost, or adds complementary exact
tasks at an acceptable cost without a major macro-accuracy regression. A
partial-accuracy gain alone is useful diagnostic evidence but is insufficient
for an ensemble slot. Final ensemble planning uses the union and overlap of
exact solved tasks, not the sum of standalone scores, and includes the runtime
cost of every member.

This is only the input-board-only mechanism gate. It must also be compared with
the model's native **full visible support set** condition on a matched panel,
AIRV budget, attempt count, and scoring rule. Here, "beat" is explicitly
Pareto/ensemble-valued: the input-only ID arm qualifies if it preserves useful
quality at materially lower runtime **or** solves different exact items that
increase the union. It need not exceed the full-support arm's standalone exact
count. Report quality, wall time, and solved-item overlap together. Full-support
pairs remain visible prompt context in that control; fresh task IDs must not be
credited with information that the support prompt already supplies. Every
cross-model stage therefore has three required references: native full
support, input-only no ID, and input-only fresh ID.

## Qwen2B checkpoint-2500 holdout diagnostic

The frozen checkpoint-2500 fresh-projected-ID recipe completed on holdout30
with support-stratified groupwise TTT (80 LoRA updates, 8 prompt updates) and
AIRV128 input-board-only decoding. All 30 predictions were frozen before the
solutions file was opened, all five support-count strata passed the corrected
prediction-only audit, and the merged run finished with `VERIFY_COMPLETE`.

The verified result was **0/30 exact tasks** and **73.7722%** macro best-attempt
cell accuracy. TTT took 252.96 seconds and decoding took 3,237.61 seconds. The
submission SHA-256 is
`d6219b425f630e40508a75a3e1ebcc012d48e004051a83415c80fdf6bb9fb746`.
This is far below the native full-support AIRV128 reference of 22/30 exact and
81.63% cell accuracy, so checkpoint-2500 fresh-ID input-only TTT is rejected as
an ensemble candidate and does not justify extending this recipe.

The initial prediction auditor failure was bookkeeping-only: it assumed one
test query per task and expected exactly 128 requested views per task. The
corrected audit expects 128 views per test query, retained the already frozen
support-2 predictions, and recorded the recovery without accessing labels.

## Execution order

1. Finish and verify the active Qwen 2B no-ID/factorized 5,000-step
   continuations and their fresh-ID holdout evaluation.
2. NVARC Qwen 4B, because it reuses the validated implementation most directly.
3. CodeT5-large, using a new groupwise LoRA/encoder-ID runner rather than the
   unpromoted thin full-finetune script.
4. Support-free DRM W1280 after tracing the now-resolved step-2.175M runtime
   and selecting a zero-parity conditioning boundary.
5. T5Gemma chunk 123, retaining its numeric-character and model compatibility
   patches.

Each stage updates this ledger with frozen configs, source/model hashes,
completion markers, verified scores, and the reason to promote, revise, or
stop before the next stage consumes substantial compute.
