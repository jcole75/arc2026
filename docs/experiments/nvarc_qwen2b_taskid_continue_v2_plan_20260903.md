# NVARC Qwen 2B rebuilt-v2 task-ID continuation plan (2026-09-03)

## Objective

Test whether a proven NVARC Qwen 2B checkpoint can retain ARC solve quality
while using substantially larger physical batches for task-local training and
input-only inference.  The model receives no support pairs in visible text; a
learned latent ID channel carries task and augmentation identity.

## Conditioning contract

- Every rebuilt-v2 chat episode is split into independent input-board to
  output-board examples.  Only assistant tokens contribute to loss.  Four
  pairs from each sampled episode are placed together in a physical batch and
  share its augmentation-instance ID; this prevents the sparse view channel
  from degenerating into one-shot IDs.  The no-ID arm uses the identical
  grouped row/pair stream.
- `family` removes only the dataset-builder's true augmentation suffix.  Rows
  from unvaried offspring sources keep their complete `puzzle_name`, while
  multiplied existing-generated sources retain their row index.
- `augmentation instance =` the unique Parquet row ordinal.  This is necessary
  because suffixes share D4 geometry (`suffix mod 8`) but their color
  permutations are task-specific; a global suffix embedding would conflate
  different transformations.
- The ID arm adds a low-rank `family_embedding + augmentation_embedding`, then
  maps it to the first attended prompt position with a shared projection.  Both
  sparse tables are exactly zero at initialization, while the projection is
  nonzero so ID gradients flow on the first update.
- Family and augmentation-instance embeddings use sparse gradients and
  `SparseAdam`; model weights and the shared projection use fused `AdamW`.
- The matched no-ID arm sees the identical row/pair stream in identical
  physical batches.
- The stateless SplitMix64 stream is indexed by seed and global example number,
  making resume independent of saved data-loader state.

### Episode-ID reuse audit

The implementation and focused test confirm that the four support examples
drawn from one augmented Parquet episode share exactly one augmentation-instance
ID.  The ID is the episode's row ordinal, not a support-pair index and not the
global augmentation suffix.  This is the intended identity boundary: different
pairs from the same task augmentation share an ID, while unrelated tasks using
the same D4/color-view suffix cannot collide.

The deterministic stream nevertheless revisits relatively few exact episode
rows.  At batch 128, the 500-step first-24-shard run makes 16,000 episode draws:
15,957 are unique and only 43 are repeats (0.27%).  The planned 5,000-step
all-32-shard run makes 160,000 episode draws: 156,826 are unique and 3,174 are
repeat draws (1.98%).  Because an embedding update can affect a later forward
pass only when its ID recurs, the continuation mainly tests recurring family
IDs plus the shared projection; it is a weak test of repeatedly trained
augmentation-instance residuals.  Final conclusions must retain this caveat.

Pretraining family/augmentation tables are saved in
`pretraining_conditioning.pt` for audit but their rows are never reused during
downstream evaluation.  A small, separately hashed
`conditioning_projection.pt` carries only the learned shared interface.  Every
evaluation or private-test task loads at most that projection, creates fresh
zero-initialized task and task-view rows, uses only that task's demonstrations
for TTT, and resets all task-local state before the next task.

## Data and storage

- Source package: complete rebuilt-v2 balanced dataset, 32 valid Parquet
  shards and 3,989,387 rows.
- The older GH200 staging path is invalid: it has only two valid shards, one
  truncated third shard, and no shards 3--31.  It must not be used.
- Dedicated run root:
  `/lambda/nfs/east-3/arc2026-nvarc-qwen2b-taskid-v2-20260903`.
- A queued staging job copies and SHA256-verifies the complete dataset and the
  step-17800 BF16 model into that root after local GPU work releases the 8T
  source disk.
- Initial experiments use the first 24 sorted shards as an NVARC-dominant
  mixture.  The trainer scans every selected `puzzle_name` and records exact
  row counts by source, family count, view IDs, paths, sizes, per-shard SHA256,
  and family-map hash before model loading.  The run is rejected if a cached
  index does not match the selected shards.
- Dataset conversion caches, checkpoints, optimizer states, and final models
  remain on NFS.
- The staged step-17800 base model now has an atomic `SHA256_MANIFEST.json`
  derived from the completed staging checksum receipt.  Short and long run
  configs freeze its hash, and both final verification and private prediction
  re-hash every listed model artifact before accepting it.

### Full-corpus visible-pair overlap audit

A complete 32-shard scan has now checked all 120 visible demonstrations from
the independent `task_31`--`task_60` panel against all 22,072,367 rebuilt-v2
demonstration pairs.  The scan covered exactly 3,989,387 rows and found zero
exact input/output-pair matches and zero matches after jointly canonicalizing
all eight D4 transforms and arbitrary color relabeling.  The three inexpensive
shape/color-frequency prefilter candidates in shard 25 were therefore false
positives.  Audit JSON SHA256:
`96a8ba3b858a411b66d18b3e63bff909214f693a8205c85abb8e00d3863adb4d`.
This rules out direct visible-pair reuse under those invariances; it does not
prove that the generator families are independent.  An equivalent full scan
of the actual ARC-2 holdout30 visible demonstrations subsequently completed.
It covered all 94 visible training pairs across the 30 tasks and the same
3,989,387 rebuilt-v2 rows / 22,072,367 generated demonstration pairs.  All 78
shape/color-frequency prefilter candidates were false positives: there were
zero exact matches and zero D4/color-canonical matches.  The challenge file
contains 50 unlabeled test inputs and no test outputs.  Audit JSON SHA256:
`a4d86217e494d638115725e4ebc81b3e9fa6c79e68e5ee4f22bbd1ebf106d357`.
As with the Hard100 audit, this rules out direct visible-pair reuse under the
stated invariances but does not prove generator-family independence.

## Experimental sequence

1. **Step-zero gate.** Load the staged model, build the sparse family/view
   table, and verify that zero conditioning leaves embeddings and reference
   logits unchanged.
2. **Memory frontier.** Run short real-data forward/backward probes at physical
   batches 8, 16, 32, 64, then 128 if safe.  Record allocated/reserved peak
   memory, tokens/s, examples/s, and the first OOM.  Do not select a batch above
   roughly 85% of 96 GB.  Capacity probes cycle known 1,864-token examples—the
   observed maximum in sampled shards—instead of relying on random short rows.
3. **Learning-rate probes.** At the selected batch, compare model learning rates
   `1e-6`, `3e-6`, and `1e-5`.  In the ID arm compare task/view rates `3e-5`,
   `1e-4`, and `3e-4`, with shorter checks if loss or ID norms move abruptly.
   Run an identical no-ID control for selected model rates.
4. **Short downstream gate.** Evaluate selected short checkpoints with fresh
   task-local state on the fixed research panel.  Select by exact solve count,
   then best-attempt cell accuracy, then wall time/VRAM.  Do not select from any
   private-test labels.  The gate consumes the hashed local independent-ID-stop
   selection and compares that horizon with 64 ID updates.  It also separates
   the factorized-trained model's weight effect from direct fresh IDs and from
   the transferred learned projection.  An independent verifier must seal the
   gate before long continuation can start.
5. **Long continuation.** Run the selected ID and matched no-ID recipes for the
   same examples, optimizer steps, data stream, schedule, and checkpoint
   cadence.  Retain restartable checkpoints and compute receipts.
6. **Final evaluation.** On the bundled ARC-2 holdout30 explicitly excluded
   from rebuilt-v2 generation, compare the original step-17800 checkpoint,
   no-ID continuation, and ID continuation under task-local TTT and AIRV. Include
   factorized-model no-ID and fresh-direct-ID ablations so projection gains are
   not conflated with changed model weights. Every holdout30 arm performs
   task-local TTT over its complete support set; no zero-update or no-support
   arm is allowed on this panel. Strict no-ID, no-support, zero-update AIRV128
   comparisons use only the separately frozen pretraining-seen-family panel,
   with a different exact pair absent from the sampled stream. This separates
   input-only pretrained behavior from gains that require support-pair TTT
   without spending the unseen holdout on an invalid condition. Every evaluator
   process runs without a solutions argument or inherited
   `SOLUTIONS` environment variable.  Only after all
   arm submissions and the frontier marker are atomically finalized does a
   separate analyzer open the development labels; the same prediction command
   therefore runs unchanged on a private test set with scoring omitted.  Report
   batch-1 accuracy plus the largest accuracy-preserving TTT and inference
   batches, peak VRAM, throughput, hashes, and label-safety receipts.

The step-17800 lineage has a separate provenance limitation: its recorded
NeMo configuration used `arc2_evaluation6` for validation, and that 720-row
split covers all 120 ARC-2 evaluation task IDs, including all 30 bundled
holdout IDs.  Thus this panel is excluded from the new continuation mixture and
the current evaluation remains prediction-before-scoring safe, but its absolute
score is not a pristine never-observed estimate.  Relative continuation arms
remain controlled because they share the same base checkpoint.  The final
report must preserve this distinction and treat private-test generalization as
a procedural claim, not as proven by the public holdout score.

## Local batch frontier already in progress

Before GH200 continuation, the RTX 3090 tested no-ID versus factorized-ID
TTT on `task_5, task_7, task_20, task_24, task_30` at physical batches 1, 4, 8,
and 16.  Every arm sees exactly 64 flattened examples per task; thus optimizer
updates are 64, 16, 8, and 4 respectively.  Decode remains batch 1.  Batch 16
delivered about 3.4 times the example throughput of batch 1, but both no-ID and
ID arms lost exact solves as the update count fell.  The queued follow-up fixes
the optimizer-update count at 64 for batches 4, 8, and 16 before drawing a
conclusion.  A separate decode-only frontier tests batches through 128 with an
identical adapted model and verifies byte-level output invariance.  Concretely,
the baseline now writes one hashed post-TTT LoRA+ID cache per task and every
larger decode batch reloads those exact tensors in a fresh process.  The
verifier checks adaptation-cache, canonical generated-token, and finalized
submission hashes, preventing independently rerun TTT from confounding the
inference result.

## Verified GH200 gates and active long run

The maximum-length memory frontier selected physical pretraining batch 128.
The factorized probe peaked at 76,401,082,368 allocated and 84,005,617,664
reserved bytes, below the preregistered 85% capacity ceiling. The learning-rate
frontier selected model LR `1e-5` and task/view LR `1e-4`.

Both 500-step short pretraining arms then completed at batch 128. The no-ID arm
finished with final loss 0.07626 and last-20 mean 0.08881 at 10.64 examples/s;
the factorized arm finished with final loss 0.07627 and last-20 mean 0.08881 at
10.48 examples/s. Their downstream Hard100 five-task gate was generated before
labels were opened and independently verified. With 64 examples per task,
the selected batch-1 no-ID reference and both linearly scaled batch-16 recipes
all scored 2/5 exact and 61.16% macro cell accuracy. Batch 16 reduced the TTT
optimizer count from 64 to four per task and raised example throughput from
4.10 to 35.65 examples/s, an 8.70x speedup. The fresh projected-ID batch-16
arm tied the no-ID batch-16 arm, so this gate supports high-batch TTT after LR
scaling but does not attribute the gain to IDs.

The independently verified short-gate receipts have configuration SHA-256
`95df834e1b86c7c5452b16eb86e8d4dec440067c0f0592371004f0d0a8679f47`,
selection SHA-256
`bc53745fd4b2e5d83bc53b73de87bfad35f67d4cc0815a7494b76c01e0df2210`,
post-frontier analysis SHA-256
`d184043b0176b129d2e45288c75a4617ad73e3f3251b983b75bb4fa3bfbda140`,
and verification-file SHA-256
`2b095175bd0f7e9f882c9c8bbded3e88339c639280df4a74265d325ba3a21581`.

The matched 5,000-step all-32-shard no-ID continuation is now active. Its
factorized peer will consume the identical row/pair stream, token count,
physical batch, optimizer-step count, base-model parameters, and model LR.
Exact FLOPs are not identical because factorized training additionally updates
sparse ID rows and a shared projection.

The live no-ID phase was launched by the original runner revision. Its original
top-level launch receipt is preserved as `config.no_id_launch.json`; the
staged handoff runner records that receipt and its hashes rather than silently
claiming the later runner revision launched the already-running process. At
step 1,800 the trainer remained healthy at about 10.73 examples/s, with latest
loss `0.06964`, recent mean loss `0.07567`, 77.5/97.9 GiB device memory in use,
and 100% GPU utilization. Checkpoints 500, 1,000, and 1,500 exist; step 2,000 is
the next scheduled checkpoint. The atomic latest-checkpoint pointer names step
1,500, whose manifest covers the 2.7 GiB model, 5.3 GiB dense optimizer state,
schedulers, tokenizer/config files, and trainer state with per-file SHA-256 and
byte counts. The trainer has not restarted. The stopped original wrapper must
not be resumed. After the no-ID trainer exits, it is terminated and replaced
only by the staged restart/resume runner, which skips the completed no-ID arm
and launches the factorized phase with an explicit two-phase provenance link.
The staged local and NFS runner copies currently match at SHA-256
`1640fc42c4fc62291352d3c6fca2fdf2afc1abc049a854f1fe87d0d6badf442b`,
and the long verifier copies match at
`738ab693369c2e1c1cda452e29e05273724a22edc5e933cd4a8075a047516304`.
The immutable original no-ID launch receipt hashes to
`a6cc4b9b265a0f2046d669129a3f7299a1adccc48d3d4c88d4a68f481eed2df3`.
The detached long-verification wrapper remains active and waits for
`LONG_CONTINUE_COMPLETE`; the local consolidator separately waits for its
verified completion marker, so neither can mistake training completion for a
verified final result.

At 2026-09-03 22:53 CDT, the no-ID arm reached step 1,950/5,000 without a
trainer restart. Latest loss was `0.093237`, the recent logged mean was
`0.075338`, and throughput remained `10.73` examples/s. The GH200 reported
77.5/97.9 GiB process/device memory and 100% utilization. The atomic pointer
still correctly names the last completed scheduled checkpoint at step 1,500;
step 2,000 is not documented as durable until its manifest exists and passes
verification. At the observed rate, the no-ID phase ETA remains approximately
09:00 CDT on 2026-09-04, after which the equally sized factorized phase begins.

The step-2,000 checkpoint subsequently committed successfully and the atomic
pointer advanced from 1,500 to 2,000. Its manifest SHA-256 is
`2fdd1acc073dd52e0fa3012aaf19fe6268f3214e884059a18b352221a2a941ed`;
all 11 declared files exist with matching byte counts and total 8,457,184,322
payload bytes. The checkpoint writer performs content-hash verification before
moving the pointer; this live audit intentionally repeated the independent
path/size checks but did not reread and rehash all 8.46 GB while training was
active. At the checkpoint step, loss was `0.074141`, recent mean loss was
`0.077435`, throughput was `10.73` examples/s, GPU utilization was 100%, and
the trainer and detached verifier still had zero restarts.
The checkpoint trainer state also binds 162,017,949 consumed target/input
tokens, all 32 data shards (3,989,387 rows; 1,999,221,217 bytes), the
471,775-family map SHA-256
`faebe9066ead30c0cfecd085c4794ac9fde39185f9ff30c14bf083d8693cd576`,
maximum observed sequence length 1,866, and the input-board-only,
assistant-loss-only prompt contract. As expected for the no-ID control, its
saved state reports mode `none`, ID dimension zero, and no conditioning rows.

The no-ID-to-factorized handoff is now guarded by the dedicated system service
`arc-nvarc-qwen2b-taskid-handoff-20260903.service`, rather than depending on a
later 30-minute monitoring poll. Its script is
`scripts/handoff_nvarc_qwen2b_noid_to_factorized.sh`, SHA-256
`81ef767d12dd2562f6393cd8f26f31ab1266b3c491fade4a500ec399e01bff1b`;
the staged NFS copy matches. It first binds the exact live no-ID PID and
command line, the frozen continuation-runner hash, and the immutable original
launch-receipt hash. After that PID exits, it requires a complete 5,000-step
mode-`none` result plus a structurally valid final-model manifest, proves no
matching trainer remains, verifies the exact obsolete wrapper is still stopped,
and terminates only that wrapper. It then waits for an empty GPU before starting
the frozen continuation as
`arc-nvarc-qwen2b-taskid-long-continue2-20260903.service`; the runner skips the
verified no-ID arm and begins factorized training. Every state transition is
written atomically to `handoff_state.json`, and any identity, hash, artifact,
or GPU-ownership mismatch fails closed. At launch the watcher was active with
zero restarts and state `waiting_for_no_id` for PID 640336.

For the final AIRV128 comparison, decode batch 64 is now an explicit hashed run
setting. The cache-controlled local decode frontier held the adapted model
fixed and showed that batch 64 was 20.57x faster than batch 1 while producing
an identical submission; batch 128 was 30.10x faster and score-identical on the
three-task panel but changed the submission bytes on an unsolved task. Batch 64
is therefore the reproducible private-replay choice. Verification JSON SHA-256
for that frontier is
`17df061247e378ac8793df9ec1cd44f4a6545da2f8ee4aa51ad7ca46dc27cd98`.
The longest challenge-only holdout test prompt tokenizes to 936 tokens and the
generation cap is 920, so batch 64 also retains ample headroom on the 96 GB
GH200. This replaces the inherited conservative batch 32 without using holdout
labels. The updated long runner and verifier require and record batch 64.

At 23:55 CDT on 2026-09-03, the live no-ID trainer remained PID 640336 at
2,250/5,000 updates. Its latest loss was `0.078731`, recent mean loss
`0.077634`, configured base model LR `1e-5`, throughput 10.730 examples/s
(6,789.10 tokens/s),
and total tokens seen 182,223,577. Peak allocated/reserved memory was
73,045,724,672/80,438,362,112 bytes; live device usage was
77,504/97,871 MiB at 100% utilization. The durable resume pointer remained
checkpoint 2,000, as expected before the next 250-step checkpoint. The exact
handoff watcher was still PID 711428 with atomic state
`waiting_for_no_id` bound to PID 640336. Both trainer and watcher had been
launched outside the current user-systemd manager, so inactive unit queries
are not failure evidence; the bound PIDs, fresh progress timestamp, and GPU
activity are the authoritative liveness checks. No recovery or restart was
performed.

At 00:11 CDT on 2026-09-04, the same trainer reached 2,325/5,000 with latest
loss `0.061858`, recent mean `0.077403`, 188,385,059 cumulative tokens, and
10.727 examples/s. GPU use remained 77,504/97,871 MiB at 100%; the handoff
watcher remained live and bound with no intervention. The latest durable
checkpoint was still step 2,000. Using the full measured 27,742.47 seconds for
2,325 updates gives 11.932 seconds/update and an updated no-ID completion ETA
near 09:03 CDT on September 4, excluding final-model serialization. If the
factorized arm sustains the same rate, its 5,000 updates would then finish near
01:37 CDT on September 5 before the preregistered holdout evaluation.

The no-ID arm reached its next durable boundary at step 2,500. The atomic
resume pointer names `checkpoint-step-00002500`, and a complete low-priority
read-only rehash verified all 11 non-manifest files: 8,457,184,324 bytes total.
The checkpoint manifest SHA-256 is
`1ae25b1acdc747f2419c110be4850ef88564e289ecb979a1764cd9ed7058d716`.
The two dominant artifacts are the 5,638,176,345-byte optimizer state
(`dec02908a6f7f3af7af8f5ce7befd293a3e22df076062cdd4f5cc1b6c5fa0c3c`)
and the 2,818,986,736-byte model weights
(`05a08f71d1b8ae1cca0d69834d7a98d817dcb0b5bee124e04ae8b836631df1fa`).
The exact file set, every byte count, and every SHA matched the manifest.

The independently parsed trainer state records mode `none`, `id_dim=0`, zero
virtual tokens, batch 128, 2,500/5,000 updates, 202,550,988 tokens, 2,500
cumulative loss observations, mean loss `0.0794122`, latest loss `0.0796803`,
and the same 3,989,387-row all-32-shard stream provenance. Live throughput was
10.727 examples/s with 77,504/97,871 MiB device memory and 100% utilization;
trainer PID 640336 and handoff watcher PID 711428 remained alive. The hash
audit used idle I/O priority and low CPU priority and required approximately
six seconds. No restart or recovery was performed.

The five durable trainer-state receipts also provide a checkpoint loss curve
without reading model tensors. Consecutive 500-update mean losses were
`0.081409`, `0.080040`, `0.079109`, `0.077553`, and `0.078950` for updates
1--500 through 2001--2500. Each interval consumed approximately 40.4--40.8
million tokens and 5,949--5,981 seconds. Loss therefore improved modestly
through updates 1,501--2,000, then rebounded by about 1.8% in the most recent
window; the continuation is learning slowly rather than showing a monotone
training-loss collapse. The configured peak LR is `1e-5`, but the verified
cosine scheduler state at step 2,500 reports current LR
`5.412896727361663e-6` after the 250-step warmup. Evaluation, not this noisy
stream loss, remains the decision criterion for whether continued pretraining
helped.

At 01:27 CDT on 2026-09-04, the no-ID trainer was still the original PID
640336 and had reached step 2,725/5,000. The latest loss was `0.095256`, the
most recent 25-update mean was `0.082166`, and throughput remained 10.72
examples/s. GPU state was 78,064/97,871 MiB at 100% utilization, with 78,042
MiB attributed to the trainer. The deliberately stopped original wrapper PID
569537 and the independent handoff watcher PID 711428 remained in their
documented states; no restart or recovery was needed. The verified step-2,500
checkpoint remained the latest durable checkpoint. At the measured pace,
the no-ID update loop still projects to finish near 09:03 CDT, followed by
final serialization and automatic factorized-arm handoff.

At 01:38 CDT the same trainer reached step 2,775/5,000 with latest loss
`0.068262`, recent mean `0.076829`, and unchanged 10.73 examples/s. GPU use
remained 78,064/97,871 MiB at 100%. Trainer PID 640336, handoff watcher PID
711428, and final-verification watcher PID 427207 retained their original
identities; no intervention was made. The no-ID ETA remains approximately
09:03 CDT because observed throughput has not materially changed.

At 04:52 CDT the original no-ID trainer PID 640336 remained healthy at
3,750/5,000 updates. Latest loss was `0.0643794`, the most recent 25-update
mean was `0.0780593`, and the cosine-decayed dense-model LR was
`1.6135921e-6` from the configured `1e-5` peak. It had consumed 304,092,110
tokens at 10.735 examples/s (6,801 tokens/s). Peak allocated/reserved memory
was 73,045,724,672/81,025,564,672 bytes; live device use was
78,064/97,871 MiB at 100% utilization. The latest durable pointer still named
the independently rehashed step-3,500 checkpoint (11 files, 8,457,184,320
bytes; manifest SHA-256
`37fe4a3a380a2da30e3ac2a74b575c53ae94d01b670bc5c8cf3510b96e71e338`).
No trainer or watcher was restarted. At the measured 11.923 seconds/update,
the no-ID phase remains on track for approximately 09:01 CDT; equal
factorized-arm throughput would put its update-loop completion near 01:34 CDT
on September 5, before final serialization and holdout evaluation.

At 05:38 CDT the no-ID arm reached step 4,000/5,000 and atomically advanced
the resume pointer. A complete low-priority independent rehash verified all 11
manifest entries and 8,457,184,322 bytes; the manifest SHA-256 is
`4e666454b463456cdb221139c3eb0be98b5ff0cc51fd02deed27c64d48bd38f7`.
The saved state records 324,464,441 tokens, cumulative mean loss `0.0789501`,
last-20 mean `0.0781280`, mode `none`, zero ID dimension, and 47,691.09 elapsed
seconds. Live progress reported loss `0.063573`, recent mean `0.078047`, LR
`1.0543e-6`, 10.736 examples/s, and 100% GPU utilization at 78,064/97,871
MiB. Trainer PID 640336 and the bound handoff watcher remained unchanged; no
restart or recovery was performed.

At 01:47 CDT the complete local verification path was re-exercised without
touching the remote run. The focused trainer, task/view-conditioning, long-run
verifier, private-prediction verifier, selected-private launcher, and
cross-experiment consolidation suites passed **48/48** tests in 5.11 seconds.
These cover resume accounting, matched arm provenance, fresh-ID projection
semantics, prediction-only private receipts, recipe transfer from the verified
selection, and final report consistency. This is a current implementation
gate, not evidence that the still-running model has completed.

The no-ID arm reached and atomically committed checkpoint 3,000 at 02:20 CDT.
A read-only `nice=19`, idle-I/O rehash verified all 11 declared files and
8,457,184,324 bytes against the checkpoint manifest; its manifest SHA-256 is
`70ebbc43a73c123678838b38d622aafb1d582fb484bfd97e7e15ee157bdfafa2`.
The atomic latest-checkpoint pointer names this exact directory and step.
Trainer state records 3,000/5,000 steps, 243,215,412 tokens, cumulative mean
loss `0.07923523`, last-20 mean `0.08226190`, 35,779.66 elapsed seconds, mode
`none`, batch 128, and the unchanged 3,989,387-row/all-32-shard provenance.
The exact scheduler state at step 3,000 reports LR
`3.7725725642960047e-6`; the most recent 500-step interval averaged loss
`0.07835022`, consumed 40,664,424 tokens, and took 5,948.04 seconds. Trainer,
handoff-watcher, and final-verifier-watcher identities remained unchanged, and
the GPU returned to its steady 78,064/97,871 MiB at 100% after serialization.

Checkpoint 3,500 subsequently committed and the trainer advanced to step
3,525 without intervention. An idle-I/O read-only audit verified all 11 files
and 8,457,184,320 bytes; manifest SHA-256 is
`37fe4a3a380a2da30e3ac2a74b575c53ae94d01b670bc5c8cf3510b96e71e338`.
State at 3,500 records 283,635,676 tokens, 41,726.91 elapsed seconds,
cumulative mean loss `0.07916273`, last-20 mean `0.08436762`, and scheduler LR
`2.265259209387867e-6`. Updates 3,001--3,500 averaged loss `0.07872772`, used
40,420,264 tokens, and took 5,947.25 seconds. The loss and throughput remain
flat while cosine decay approaches the end of the no-ID arm.

At 07:25 CDT the original no-ID trainer had resumed through step 4,525 after
atomically committing checkpoint 4,500. A narrowly scoped independent rehash
verified all 11 declared files and 8,457,184,318 bytes in 4.93 seconds; the
checkpoint manifest SHA-256 is
`8124f36e7c53ad98a3562d855da3b9522e6484726f1012853aef3a1027053967`.
Step 4,500 loss/recent mean were `0.079716/0.076771`; post-save step 4,525
reported `0.081024/0.075167`. Throughput remained 10.74 examples/s and live
GPU state returned to 78,064/97,871 MiB at 100% utilization. Trainer PID
640336 remained unchanged, so this was a normal checkpoint pause rather than
a restart or recovery.

## Reproduction artifacts

- Continued trainer: `scripts/train_nvarc_qwen2b_taskid_continue.py`
- Local TTT runner: `scripts/nvarc_qwen_task_aug_embedding_lora_ttt.py`
- Cache-controlled decode driver:
  `scripts/run_nvarc_qwen2b_inputonly_decode_frontier.sh`
- Decode verifier: `scripts/verify_nvarc_qwen2b_decode_frontier.py`
- Batch-frontier driver: `scripts/run_nvarc_qwen2b_task_id_batch_frontier5.sh`
- Verified NFS staging driver: `scripts/stage_nvarc_qwen2b_taskid_v2_to_gh200.sh`
- Focused tests:
  `tests/test_train_nvarc_qwen2b_taskid_continue.py` and
  `tests/test_nvarc_qwen_task_aug_embedding_lora_ttt.py`
- Private prediction-only wrapper:
  `scripts/run_nvarc_qwen2b_private_prediction.sh`
- Verified-selection replay wrapper:
  `scripts/run_selected_nvarc_qwen2b_private_prediction.sh`
- Private prediction verifier:
  `scripts/verify_nvarc_qwen2b_private_prediction.py`

The private wrapper accepts a challenge file but no solutions file, removes
the `SOLUTIONS` environment variable for both prediction and verification,
verifies every model artifact against its manifest before evaluation,
hash-binds the model manifest and runner/evaluator/verifier code, and writes a
completion marker only after verifying task-local cache hashes, deterministic
AIRV views, fresh-ID semantics, submission coverage, and absence of score
state.  Its verifier deliberately has no solutions argument.  The final
selected model and hyperparameters will be exercised through this same path
after the development-only comparisons finish.

After long verification, replay the selected recipe without manually copying
hyperparameters:

```bash
scripts/run_selected_nvarc_qwen2b_private_prediction.sh \
  /path/to/long/verification/final_verification.json \
  /path/to/private_challenges.json \
  /path/to/private_prediction_run
```

The selection launcher first checks the frozen model-manifest, generic-runner,
and optional projection hashes from the long verification receipt, then passes
the recorded TTT batch, AIRV decode batch, LoRA LR, ID LR, and ID stopping point
to the prediction-only wrapper. The current preregistered decode batch is `64`:
it was the largest cache-controlled setting that reproduced the batch-1
submission byte-for-byte, whereas batch `128` changed an unsolved task despite
matching aggregate score. The long verifier also records the selection-launcher
hash so a private replay can freeze both layers of the wrapper. An executed
selected replay additionally records and verifies the long selection receipt
and outer-launcher hashes, then proves that its model, conditioning mode,
projection, TTT batch, decode batch, learning rates, and ID stopping point match
that development-selected receipt before writing `PRIVATE_PREDICTION_COMPLETE`.

## September 4 continuation and stopping-point correction

The matched no-ID continuation completed all 5,000 updates. It consumed
405,849,268 tokens in 59,564.05 seconds, with final loss `0.0699965`, all-step
mean `0.0787504`, final-20 mean `0.0813069`, and peak allocated/reserved memory
68.03/75.46 GiB. Checkpoint-5,000 and final-model manifest SHA-256 values are
`efeda5d9322a1c2f923628eea26c5f0182e1790c1d8a5c6418356d7fa992a156`
and `67a6439c05c0f35a3b307576d3807850e833203f20204e757e9418e693d132f5`.
The matched factorized continuation launched after the completed trainer's
zombie was safely reaped. At 09:12 CDT it had reached 50/5,000 updates with
recent mean loss `0.0804710`, 10.53 examples/s, 81,022/97,871 MiB device use,
100% utilization, and zero service restarts.

The frozen downstream `ttt64` evaluation remains a useful reproduction of the
development-selected short recipe, but it is no longer considered a tuned
stopping-point result. In particular, its batch-16 arms consume 64 examples
per task in only four optimizer updates. Separately, the local groupwise
factorized-ID curve improved monotonically through 64 updates, while its fresh
ID rows had been optimized for only eight updates. A prediction-only local
256/512/1,024 grouped-update frontier with 128 ID updates and AIRV128 is now
running. Once it seals, its selected horizon will inform an additional
fresh-ID grouped evaluation of the continued checkpoints; the frozen `ttt64`
arms will be retained as short-horizon baselines rather than overwritten.

The follow-up grouped evaluator is implemented separately as
`scripts/nvarc_qwen_groupwise_projected_task_id_lora_ttt_decode_split.py` so
the frozen local and GH200 runners are not modified in place. It loads only
`projection.weight`, freezes that projection, and initializes new zero
low-rank task and task/view rows for the evaluation tasks. Six focused tests
cover zero equivalence, row indexing, mode-specific freezing, malformed
checkpoints, argument routing, and receipt hashing. Because the ARC-2 holdout
contains 2--6 visible support pairs per task, the reproducible private-safe
grouping rule will stratify tasks by that visible support count (groups of
8/14/5/2/1) before merging predictions. This grouping uses no outputs or
scores and preserves one example per task per grouped update.

`scripts/merge_audit_nvarc_groupwise_support_strata.py` now performs the
prediction-only merge. It derives the expected partition from challenge-side
support counts, rejects test outputs, verifies every stratum's completion and
artifact hashes, checks recipe consistency, preserves group-scaled learning
rates explicitly, and emits a score-free merged submission and audit.
`scripts/analyze_nvarc_groupwise_support_strata_frontier.py` refuses to open
solutions until every preregistered merged arm is complete and hash-frozen,
then scores exact/cell accuracy host-side. Fourteen focused projected-runner,
merge, and delayed-scoring tests pass.

The complete GH200 launcher is
`scripts/run_gh200_nvarc_qwen2b_groupwise_support_strata_frontier.sh`. It will
not run until both the original long-run verifier and a verified local horizon
receipt exist. It compares the original no-ID model, continued no-ID model,
continued factorized model without IDs, and continued factorized model with
fresh projected IDs. Within each visible-support stratum, prompt and LoRA LRs
scale linearly with group size; every model arm uses the identical formula.
An independent verifier rehashes the transferred horizon selection, verified
long-run receipt, projection, model configs, code inputs, merged arms, and
prediction audits; it independently recomputes exact/cell scores, LR scaling,
support partitions, update/example accounting, and final selection before
writing its verification marker. The launcher, projected evaluator, merger,
delayed scorer, verifier, and horizon selector now pass 29 focused tests.

All five files were staged under new names in the GH200 NFS repository at
09:35 CDT. Local and remote SHA-256 values match, all four Python files pass a
remote AST parse, and the shell driver passes remote syntax validation. The
active trainer remained PID 809629 at 100% utilization with zero service
restarts. This was staging only: the driver cannot launch until both required
verification receipts exist. The machine-readable staging receipt is
`docs/experiments/nvarc_qwen2b_groupwise_support_strata_staging_20260904.json`.

A separate local watcher now waits for the complete 256/512/1,024 frontier
and emits `horizon_selection.json`. It includes the sealed 32/48/64 points,
uses exact count then macro cell then TTT time, and refuses to mark the
selection verified when 1,024 is still better than 512; that case produces an
explicit `HORIZON_EXTENSION_REQUIRED` marker for a 2,048-update continuation.

The transfer gate now covers the complete adaptive policy. A final selector
combines the verified 32--1,024 records with 2,048 and, if triggered, 4,096;
it keeps an earlier globally superior point rather than assuming the latest
endpoint wins. It emits a transferable `status=verified` receipt only when the
endpoint is bracketed. If 4,096 is still improving, it emits
`unbracketed_at_4096` and refuses the GH200 evaluation handoff. The GH200
driver accepts every preregistered candidate horizon from 32 through 4,096.

The original local staging watcher was stopped before it could emit anything
because its already-open shell still contained the pre-ID-stop handoff logic.
Its replacement is
`arc-nvarc-qwen2b-adaptive-horizon-stage-gh200-v6-20260904.service`. The remote
zero-GPU watcher is
`arc-nvarc-qwen2b-groupwise-support-strata-20260904.service`; it requires both
the hash-verified transferred horizon receipt and the long-run verifier marker
before invoking the evaluator, which itself also waits for an empty GPU.
Neither watcher changes the active trainer. The expanded focused suite passes
44/44.

An audit then exposed an asymmetric horizon gap: the no-ID group-30 arm had
been LR-tuned at 128 updates (`1e-3`, `2e-3`, and `3e-3`), but its winning
`2e-3` recipe ended at the largest tested update count. It was therefore not
independently bracketed while the factorized arm was being extended. A
prediction-first no-ID continuation at LR `2e-3` is queued for
256/512/1,024 updates with AIRV128 and exact deterministic-schedule-prefix audits back to the
existing 128-update run. It runs before optional factorized 2,048/4,096 work
or the selected-horizon handoff. If no-ID is still improving at 1,024, its own
adaptive extension runs 2,048 and conditionally 4,096; an improving 4,096
endpoint fails closed and blocks handoff. Upper runner and verifier SHA-256 values are
`ee1c1b051f55a75165241137b876aefc778bb172c3b6bf74afe78498095e4661`
and `66795ca4e83c8183c3da73f806a299378754ae5c435d74e02f71f2c0881ef40e`.
Adaptive runner and verifier SHA-256 values are
`7bd4acfe3cec3094881f74f977ac68a91b269a1fec27c9cd43f8f566e08cbd61`
and `5986c45bd7a5a9f3156488737658be5629cb7ad5165d8bc476c1ce7acb80f403`.
The active dependency-chain contract suite passes 23/23 and verifies that the
selected-ID-stop sweep and remote receipt transfer cannot begin until this
independent no-ID frontier is verified and its endpoint is bracketed.

### Intermediate continued-pretraining gates

The original long driver saved checkpoints every 500 updates but deferred all
ARC evaluation until both 5,000-update arms finished. That was too weak a
safeguard against wasting the second long arm on a catastrophically degraded
trajectory. A separately owned controller preregisters and evaluates matched
no-ID and factorized checkpoints at updates 500, 1,000, and 2,000.

The first controller version incorrectly proposed no-TTT AIRV on unseen
holdout tasks. That cannot test the intended input-only pretrained behavior:
without TTT or support consumption, the task must already be represented in
pretraining. It was stopped before checkpoint 500 and produced no predictions.
The replacement retention panel replays the exact seed-42, batch-128,
four-pairs-per-instance sampler. It selects ten of the most frequently exposed
task families by update 500, uses a row that was actually sampled for each,
and holds out a different exact pair. Pair hashes prove that every evaluation
pair is absent from all 256,000 sampled examples through update 2,000. Each
checkpoint runs zero optimizer updates and its decode prompts contain only the
test input board. The ARC-format demonstrations remain in the challenge file
for schema compatibility, but the evaluator receipt and independent verifier
require zero support examples consumed. Challenge SHA-256 is
`7a0259b37ac9e76a186f2dfa4fb8b9f84b8fd8a34907afe6efecf258bc0f4712`.
At each gate the controller waits for complete SHA-256 checkpoint manifests,
stops only the owned training service, waits for the GPU to empty, freezes both
submissions before opening labels, and resumes from the exact checkpoint when
the conservative gate passes.

All three checkpoint pilots measure only within-pretraining-task,
heldout-pair retention. The excluded ARC-2 holdout30 is not used for an early
mechanism pilot, checkpoint selection, or no-TTT decoding. It is reserved for
the final task-local TTT comparison: every provided training pair participates
in the update stream, each held-out task receives fresh ID rows, and query
decoding remains input-board-only. ID-mechanism and horizon tuning therefore
uses development/pretraining-seen panels rather than feedback from holdout30.

The retention stop rule is deliberately conservative:
stop only when the factorized candidate loses at least two exact tasks and ten
macro-cell points, or loses twenty macro-cell points regardless of exact
count. A stopped gate leaves the trainer down for review; an infrastructure
failure also fails closed rather than silently spending the remaining compute.
Controller, independent-verifier, and panel-builder SHA-256 values are
`86b154efd96cd3f76909b9b1f069e8c77a3113f0fb2d67ef7ac37291abdbfe5f`,
`4f76dc6c47c859c9017fcb259e9a24427b4f22baf37461e542f4ff610c96c39e`,
and `dfa527f00f7af521a4505c84442e25d45e60f397e49996b1720855c57713781c`.
The original v5/v6 units were replaced before checkpoint 1,000 by
`arc-nvarc-qwen2b-checkpoint-early-gates-v7-20260904.service`; the trainer was
not interrupted and the controller uses no GPU resources while waiting. Resumption
requires the verifier to
independently recompute exact/cell scores and the preregistered stop decision,
and to validate checkpoint-manifest, prediction, analysis, and code hashes.
The verifier explicitly records that excluded holdout30 was not used.
The pause preflight also requires `latest_checkpoint.json` to point exactly at
the hash-verified checkpoint. This closes the atomic-save interval in which
the checkpoint directory exists but the wrapper would not yet know to pass
`--resume`.
The resume path now waits for the stopped transient trainer unit to unload
before recreating it, eliminating the observed step-500 restart/unload race.
An independent zero-GPU resume auditor now seals the checkpoint, latest-pointer,
emitted `start_step`/`model_source`, live `--resume` command, service restart
count, and gate-verification hashes after checkpoints 1,000 and 2,000. A
retrospective live test at checkpoint 500 passed with receipt SHA-256
`46212f32c177797aceb6f5b03720df5f5e7ed436016a48a0aa3b412c3dde88ea`;
the watcher and verifier SHA-256 values are
`855a3ea3cce49b41ca4a211bcfff2be6a2953cb34bd73ec784fd974fbb7022c9`
and `029acd2d354293d5b2223f85b2eb2cfa530a70792084bf367e20c5da465d44e0`.

Checkpoint 500 passed. Both the continued no-ID and continued factorized
checkpoints solved the identical three tasks out of ten and obtained identical
macro best-attempt cell accuracy of `0.5570905285190999`. Their submissions
were byte-identical (SHA-256
`70b1b47c2530b7d0977c1ef03cd6391ddf2606b99b74be494d2e169386dabf99`).
The independent verifier confirmed zero optimizer updates, zero consumed
support examples, panel/hash integrity, and a `continue` decision. Two launch
wiring faults failed closed after the owned trainer was paused: missing staged
mechanism files/dependency path, then transient-unit recreation on resume.
Neither changed predictions or scores. The completed prediction artifacts were
reused, the verified decision was preserved, and the trainer resumed from the
exact step-500 checkpoint with `--resume`. The corrected controller SHA-256 is
`86b154efd96cd3f76909b9b1f069e8c77a3113f0fb2d67ef7ac37291abdbfe5f`.

The same protocol correction is staged for the final no-TTT/AIRV128
pretraining comparison. A separate 30-task panel was frozen before training
completed. Its families receive 16--23 sampled exposures each by update 5,000,
and each query pair is hash-proven absent from all 640,000 sampled examples.
Its challenge/solution SHA-256 values are
`e05ef0e7b094dd3c3053362b0e2e0b2d56a7d2fa30a7fa03840e72dc2295e272`
and `32c7ce8391132c5d9b55d7c46549bf567ef6aaa801e5b62e40c54328cffc2551`.
The final zero-update arms will use this panel, while demonstration-trained TTT
remains on excluded holdout30. Its demonstrations are used only for task-local
gradient updates; query decoding remains input-board-only. Updated
runner/verifier SHA-256 values are
`0e4fbb7cccebdecb7e6edcefc42347712afc65e7495e27518582acb0da4f8309`
and `f360d093e7e24422bea0f749103fefe955bb92e933487a3a29758d219ea3cf5b`.
They are staged as an atomic pair and will be promoted only during the next
owned checkpoint pause, avoiding mutation of the live shell process.
Their preregistration now carries separate machine-checked arm lists for the
pretraining-seen zero-update retention panel and excluded-holdout30 TTT panel.
The latter rejects every zero-update arm and requires each provided support
pair to have a positive consumption count before scoring.
Before any training or evaluation is launched, the runner also reads only the
holdout challenges, records every task's support-pair count, and fails if its
deterministic 64-example TTT stream cannot cover the complete support set.
The staged evaluator has SHA-256
`94acdd609b2711e7c9ddf0c5662a42228f6d3dd902f4fab313e51e2954aa35f8`;
each task report now records the example count for every original support pair,
and final verification requires every count to be positive and sum to the
recorded support-example total.
The label-free private-prediction verifier enforces the same challenge-only
coverage proof; its staged SHA-256 is
`5bbd1d5203d54f947504f9e0c6b711e13d4f56eb9af5aa5586c68489e3fffef7`.

An independent sampler-replay verifier reconstructs every seed-42 row and
pair selection directly from the 32 Parquet shards. It verified all ten early
panel tasks across 256,000 sampled examples and all 30 final-panel tasks across
640,000 sampled examples. Every held-out exact-pair hash remained absent and
every challenge/support/solution grid matched its recorded source row. The
verifier and two verification-receipt SHA-256 values are
`41791ff4f5065d47a749978855a955b50b2cfd09b64ecde728542ced6f0b73dd`,
`45dd928b126ef82ea1495152fe7befeebd20d5bb722a8745a7f061a90a4267d3`,
and `25e233b6172394395f1b8b8445392e8bc2e308340ab34ff96bd84f38516d350c`.
Each gate verification also records the shape, L2 norm, and nonzero-row count
for the family table, augmentation-instance table, and projection, plus the
conditioning-state SHA-256. This distinguishes an active-but-unhelpful ID
mechanism from a wiring failure that left its sparse rows unchanged.
The machine-readable staging receipt is
`docs/experiments/nvarc_qwen2b_checkpoint_early_gate_staging_20260904.json`.

Before checkpoint 500, the deterministic matched stream provides a useful
but non-decisive training sanity check. Across all 16 common 25-step log
windows through update 350, the mean factorized-minus-no-ID interval-loss
difference is `-0.00000106`. Representative recent-window means at updates
100/200/300/350 are respectively `0.078729/0.083560/0.082070/0.085696` for
factorized versus `0.078731/0.083554/0.082064/0.085693` for no ID. Thus there
is no evidence of training-loss divergence so far. This does not establish an
ARC benefit: zero-initialized ID rows make early trajectories nearly equal,
and checkpoint retention gates plus development-set mechanism tests remain
required.

At checkpoint 1,000, the retention gate again passed: continued no-ID and
factorized were identical at 3/10 exact and `0.5570905285190999` macro cell.
The factorized state was confirmed active rather than unwired, with 31,876
nonzero augmentation rows, 27,381 nonzero family rows, and all 2,048
projection parameters nonzero. The first resume-audit attempt observed a
short race between the rewritten resume config and the next progress write.
The watcher was corrected to require both artifacts to record the resume step;
its SHA-256 is now
`07fbfead0a83b3607240d005b2edc74ade2853e7283a458c237aa56fa99b4146`.
Exact resume was subsequently verified at completed step 1,025 with zero
service restarts, receipt SHA-256
`cbe2dfd501fbdafa3b14801bd9f1c75b699283da98d0771461fc6c4a922213b4`.

At 13:45 CDT on 2026-09-04, factorized pretraining was healthy at step
1,275/5,000 with latest loss `0.078152`, recent mean loss `0.079472`, and
10.523 examples/s. The checkpoint-2,000 gate ETA was about 2.45 hours and the
remaining raw training ETA about 12.6 hours, excluding gate and final
evaluation overhead.

### Checkpoint 2,000 and independently bracketed horizons

At 16:43 CDT on 2026-09-04, the corrected continuation pair had been promoted
at the owned checkpoint-2,000 pause. Exact resume was independently verified:
`latest_checkpoint.json` and `model_source` both resolve to the manifested
step-2,000 model, the live command contains `--resume`, progress restarted at
2,000 and was observed at 2,025, and the service had zero restarts. The
step-2,000 pretraining-seen/held-out-pair retention gate passed with identical
results for continued no-ID and factorized training: 3/10 exact and
`0.5570905285190999` macro best-attempt cell accuracy. Holdout30 was not used.

The second-GH no-ID upper horizon completed prediction-first evaluation and
verification. Results at 256/512/1,024 updates were respectively 5/30 at
52.5357%, 5/30 at 54.5893%, and 0/30 at 40.1152%. Because 1,024 regressed,
the endpoint is bracketed at 512 and neither 2,048 nor 4,096 was launched.
Combined with the local fresh projected-ID sweep, the transferred verified
horizon receipt selects no-ID at 512 updates with LoRA LR `2e-3`, and fresh
projected IDs at 80 updates with eight prompt updates, LoRA LR `2e-3`, and
prompt LR `3e-2`.

The fixed dev10 checkpoint-2,000 four-arm gate then completed all predictions
and audits. Continued no-ID led with 4/10 exact and 51.9919% macro cell,
followed by factorized-model/no-ID and the original model at 3/10 and 49.7697%,
and factorized-model/fresh-projected-ID at 2/10 and 47.8649%. Fresh IDs lost
two exact tasks and 4.13 macro-cell points versus continued no-ID, which does
not trigger the preregistered severe-regression rule. The selected-arm result
therefore favors continued no-ID at this checkpoint.

All checkpoint-2,000 predictions were frozen before label access. Postprocessing
then exposed two infrastructure-only defects: the analyzer imported `peft`
solely to obtain an atomic JSON helper in an environment without PEFT, and its
Markdown renderer attempted to format a missing group-1 speedup. The complete
analysis JSON had already been atomically written. Independent verification
also exposed that its checkpoint-manifest recheck used the nested model path
instead of the checkpoint root. Recovery reused the frozen submissions, kept
the preregistered code files unchanged, rechecked complete manifests at their
correct roots, and produced verified analysis and verification receipts with
SHA-256 `b7e17263e053ca016cdf23078413bdcef39ee4544293517da9a3862d92821222`
and `9b827ca16e52848186dd66f55ccf5f83d835321fd44a9c684498781550f6f2dc`.
No TTT or AIRV prediction work was repeated.

Training subsequently reached step 2,125/5,000 with latest loss `0.098491`,
recent mean loss `0.077347`, 10.50 examples/s, 80,605/97,871 MiB allocated,
100% utilization, and zero restarts. Raw training ETA is approximately 9.7
hours from that observation, before final verification and holdout evaluation.
The second GH200 now runs the zero-GPU
`arc-nvarc-qwen2b-groupwise-support-strata-20260904.service` waiter. It has the
verified horizon transfer and will start the four-arm support-stratified
holdout30 frontier only after the 5,000-step long-run verifier marker exists.

### Final stop decision at checkpoint 3,000

The checkpoint-2,500 fresh-projected-ID holdout30 diagnostic completed
prediction-first across all five visible-support-count strata. The corrected
query-aware audit and merged verification passed, with final
`PREDICTIONS_COMPLETE` and `VERIFY_COMPLETE` markers. It scored **0/30 exact**
and **73.7722% macro best-attempt cell accuracy**. TTT took 252.96 seconds and
AIRV128 decoding took 3,237.61 seconds. The submission SHA-256 is
`d6219b425f630e40508a75a3e1ebcc012d48e004051a83415c80fdf6bb9fb746`.
This is decisively inferior to the native full-support AIRV128 reference of
22/30 exact and 81.63% cell accuracy, and therefore fails both the quality and
complementary-solve promotion criteria.

At the user's stop decision on 2026-09-04, training had reported step 3,025 of
5,000, latest loss `0.070206`, recent mean loss `0.078022`, and 10.529
examples/s. The trainer and its dependent verifier/frontier/consolidation
waiters were stopped cleanly. The latest durable artifact is checkpoint 3,000;
all 13 entries in its SHA-256 manifest were independently rehashed and passed.
The manifest SHA-256 is
`802fca431d98bb8452dee3633ca76c4a6d4cf83e2a95e2cb3e877bbd49c6b2e1`.

Conclusion: longer task-ID continuation did not produce evidence that the
input-board-only fresh-ID route can approach the full-support condition. The
5,000-step run and final four-arm frontier are cancelled; checkpoint 3,000 is
retained on NFS for provenance, but this branch is not an ensemble candidate.
