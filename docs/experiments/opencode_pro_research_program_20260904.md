# OpenCode research program

Source: [Pro discussion, ARC2 ARC3 Recommendations](https://chatgpt.com/share/6a9b67e3-f07c-83ea-993d-a6c3999830a1), read in full on September 4, 2026.

## Objective

Improve ARC2 task-macro top-2 score delivered before the global deployment cutoff by compressing useful OpenCode hypothesis, implementation, verification, and repair trajectories. Preserve capability and candidate delivery. GH200 timings are development evidence; promotion requires the actual four-L4 deployment runtime.

The user authorized this goal and GH200 research on September 4. Live inspection found 192.222.56.189 idle, its existing qwen38-nvfp4 server stopped, no compute processes, no research services or tmux queues, and NFS mounted. Use this host. Do not change workloads on other hosts. Do not rent hardware or publish a submission as part of this initial phase.

## Sequence and gates

1. Freeze the current runner and model identity. Test candidate preservation through timeout/recovery and atomic finalization. Reconstruct historical training-verifier trajectories and measure tokens before first code, productive repairs, and work after a full training pass. Separately diagnose frozen candidate oracle coverage minus delivered top-2 coverage and deadline losses; labels stay in the offline scorer.
2. Extract eligible trajectories before regenerating data. The existing capture16 corpus was collected from previously evaluated tasks; quarantine it from the new training corpus. It remains diagnostic material. Freeze a public-training-only collection pool and disjoint development/confirmation IDs by salted task-ID hash, without scores, outputs, shapes, or runtime selection. Exclude evaluation IDs and historical panel IDs conservatively. Synthetic expansion must split by generating program/mechanism family.
3. Capture a bounded four-task teacher pilot with the existing 27B model, exact HTTP contexts, native write/edit tools, isolated Bubblewrap, and training-only execution feedback. Preserve failed trajectories too. Reconstruct verifier states and retain useful hypotheses, tests, backtracking, and repairs. Do not optimize for brevity alone.
4. Train the existing 27B with a low-dose trajectory-compression LoRA first. Compare unchanged base and adapter with matched policy, repeated fresh sessions, and fixed global budgets on development. Select at most one checkpoint before confirmation. Require no quality/protocol regression plus either higher cutoff score or a meaningful reduction in total wall time at tied quality. Freeze numerical thresholds before training.
5. Choose one 4–8B proposal/repair student after checking available compatible checkpoints. First test teacher-rule implementation using only allowed examples, then train on the same eligible data. Test student-first bounded repair and teacher escalation only if this diagnostic succeeds. Include teacher, transfer, loading, and student costs.
6. Expand only a passing branch; add on-policy corrections from student mistakes. Compare realistic four-L4 layouts under an unchanged initial solver policy. Keep stronger reasoning available for unresolved hypotheses.
7. Latent communication is optional, after a useful ordinary text handoff exists. Its initial cap is 48–72 GH200 hours, including compatibility work, and it must beat the student alone, text handoff, and the best single-model system at matched deployment cost.

## Evaluation contract

- One deterministic synchronous transform(grid) per task, shared across queries.
- Only supplied training pairs are executable feedback; test inputs are prompt-only, with host execution after generation. No query labels in generation or training bundles.
- Freeze predictions before host scoring; keep scorer outputs outside training and model contexts.
- Treat perfect demonstration fit as a training pass, not a query solve.
- Record exact task-macro and query hits, distinct valid attempts, candidate preservation, wall time, token usage, teacher/student costs, memory, hashes, runtime identity, and failure classes.
- Previously evaluated or training-used tasks cannot become an unbiased confirmation set. Track provenance explicitly.
- Check source and output manifests; use unique NFS run roots and bounded services. Do not overwrite existing artifacts or stop unrelated processes.

## Planning horizon

September 4–10: baseline, delivery audit, candidate diagnostic, eligible data pilot, initial deployment measurements. September 11–24: sequential 27B and student pilots. September 25–October 15: expand passing branches and bounded handoff research. October 16 onward: repeated confirmation and deployment freeze. These are the Pro discussion's planning windows, not promises of unverified results. ARC3 is a separate program; its compute allocation is not silently consumed here.

## Initial status

Goal active. Phase-zero reconstruction completed on GH200: 16 historical tasks, 19 solver mutations, 14 eventual demonstration passes, and 983,376 output tokens. 84.34% of output tokens preceded the first solver mutation (including the never-write task); 72.48% belonged to turns with no completed action. These descriptive fractions do not establish that the reasoning is dispensable.

99 focused tests passed, including candidate escrow, output checkpoint recovery, native-mutation verification, and journal reconstruction. Two journal fixtures lacked the call IDs required by the existing fail-closed parser; only their fixtures changed. The analyzer's old hard-coded three-task rescue advice was corrected to derive the count from this panel: six eventual passes first mutated after turn six. Its numerical token accounting was unchanged; two analyzer tests passed again.

The frozen public-training inventory contains 767 eligible IDs after conservative metadata exclusions: 16 reserved development, 16 reserved confirmation, and 735 training-pool IDs. The four-task pilot is e9b4f6fc, 4347f46a, c35c1b4c, b9b7f026. This is a bounded metadata provenance check, not proof of family independence or an exhaustive review of every historical trajectory.

Initial launch completed the historical audit but rejected the pilot before inference because the new panel lacked protocol/source metadata. Cleanup stopped the server. Retry1 validates the panel through the production loader and retains the exact same task split. It runs as `arc-opencode-pro-phase0-retry1-20260904.service`, bounded to 90 minutes, with a 35-minute generation deadline. See the adjacent start receipt for hashes and NFS paths. No new adapter is trained or promoted; the candidate-selection-gap and actual-L4 gates remain pending.

## Frozen candidate diagnostic

The new offline `analyze_opencode_candidate_delivery.py` independently checks dashboard gold against the solutions file, validates complete query manifests, hashes inputs, and distinguishes raw from protocol-filtered scores. Three tests cover unequal query-count task weighting, dropped candidates, label/manifest mismatches, and protocol filtering.

On the historical c30 and completed c8 full30 snapshots, the saved candidate-pool oracle equals delivered top-2: respectively 13.333333/30 and 13.666667/30. Each has all 50 second slots absent. The c8 protocol-filtered result is 12/30 with two tasks flagged; this stricter diagnostic is reported separately rather than silently relabeling the historical raw score. See `opencode_pro_candidate_delivery_diagnostic_20260904.json` for source hashes and task-level counts.

This zero gap covers saved precommit, pre-reconciliation code, final code, and delivered slots only. It does not cover every intermediate solver state or the cross-run candidate union. It offers no evidence for training a selector ahead of search compression. Exact deadline losses remain unidentifiable from these final snapshots: per-task durations are not global publication timestamps. Future experiments need durable timestamped publication snapshots before claiming a cutoff curve. No scored artifacts were admitted to teacher generation or training.

## Data expansion queued

The public-training split passed an independent source-hash, ID-disjointness, official-evaluation-exclusion, historical-exclusion, and exact-demonstration-set duplication audit. Three tests verify rejection of duplicated tasks and prohibited IDs and the explicit limit on family-independence claims. Results are in `opencode_pro_split_audit_20260904.json`.

The next 16 tasks are positions 4–19 of the unchanged frozen training pool. `arc-opencode-pro-collection16-20260904.service` waits for the live four-task pilot to finish successfully, verifies its corpus hashes and at least one productive full-pass action, then performs a fresh idle-GPU check before starting collection. It does not interrupt the pilot. Collection has eight workers and a 70-minute generation deadline; the combined queue and execution is bounded to four hours. A separate observer preserves coherent submission/checkpoint pairs from the beginning, with conservative observed availability timestamps. The first pilot's observer began after three task publications, so its earlier delivery curve is incomplete.

The older full-context trainer is tied to an 18-example action-only experiment. It has not been reused as a substitute for training compact hypothesis/program/verification/repair trajectories. Adapting the training path and validating compact targets remain required before gradient updates. See `opencode_pro_collection16_plan_20260904.json` for the frozen task list and bundle identity.

## Compaction extraction implementation

`prepare_opencode_compaction_requests.py` prepares teacher explanation requests from a completed, hash-verified collection. It joins corpus rows to the unique native mutation by call ID and before/after source hashes, checks demonstration-fixture identity and verifier equality, and admits only tasks with complete clean query records from the frozen training pool. The requests include demonstrations, prior code, corrected code, and training-verifier feedback; query inputs and outputs are omitted. Five tests cover that projection, invalid transform signatures, and manifest traversal rejection.

Outputs are explicitly `PREPARED_NOT_TRAINING_APPROVED`: compact explanations have not yet been generated, and executable input-immutability checks, tokenizer/loss-boundary audits, and matched development generation remain required. The script is staged on GH200 at `/home/ubuntu/arc2026-staged/prepare_opencode_compaction_requests_20260904.py`. Run it against the completed pilot and then collection16, keeping each output in its own NFS directory. Do not repurpose historical scored traces as approved training data.

## Pilot completion and transport recovery

The pilot generated all four task records. Three tasks passed their demonstrations; c35c1b4c missed one cell on one demonstration. No query correctness claim is made. Journal reconstruction found four mutations and no unsupported mutations. Corpus building initially failed because three request directories had no completion record and no captured response bytes after proxy shutdown. The dependent collection16 queue stopped, and the owned server shut down.

Recovery retained the original failed run without modification. A separate capture view excluded only those three response-empty orphan requests, with hashes for all their raw files. The existing strict corpus builder then matched every executed mutation to a complete captured response: four productive examples, three full-demonstration passes, zero unmatched mutations. Three nonempty broken-pipe streams were also preserved and excluded by the builder's established policy. Recovery did not rerun generation or fabricate response completion records.

The recovered corpus is at `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_phase0_recovery1_20260904/pilot/corpus`. Compaction extraction completed and prepared four teacher explanation requests at `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_phase0_compaction_requests_20260904`. These remain unapproved for training. See the recovery receipt and compaction request manifest in this directory.

Collection16 restarted from the verified recovery under `arc-opencode-pro-collection16-retry1-20260904.service`. Its task IDs and inference policy are unchanged. Shutdown now closes the owned model server before the capture proxy, and an audited capture view handles response-empty failures while retaining the requirement that every executed mutation match a complete response. A publication observer runs from the beginning. This is data collection, not a trained-model gate.

## Target recheck and queued explanations

The four extracted pilot programs were independently re-executed on demonstrations in isolated Bubblewrap workspaces with query inputs absent. All reproduced their earlier exact-pair/pass counts; three passed fully and none mutated inputs. The report is `opencode_pro_compaction_target_recheck_20260904.json`. This is executable demonstration evidence, not query generalization or training approval.

`generate_opencode_compact_explanations.py` is implemented and staged. It checks the recheck receipt, preserves exact request/response bodies, permits no tools, requires terminal JSON with four bounded explanation fields, and rejects malformed or overlong results without retries. It uses at most two requests at once and 8,192 completion tokens per request. A focused test covers response schema, word cap, and tool-call rejection. These are post-hoc descriptions grounded in programs and demonstrations; their semantics are not automatically proven.

`arc-opencode-pro-compaction-20260904.service` waits for collection16 to finish successfully, extracts and independently rechecks its programs, rechecks idle GPU ownership, and then generates explanations for the pilot and collection16. Its owned server is stopped on exit. It performs no training updates. The queue receipt records script hashes and pending training work. At the latest check, collection16 had four completed tasks and eight active requests.

## First 27B gate frozen

`opencode_pro_27b_compression_gate_20260904.json` preregisters a single low-dose 27B LoRA, assistant-only compact explanation/program targets, fixed data-admission requirements, two development replicates, and separate comparisons against compact BF16 base and the original NVFP4 OpenCode champion. The runtime/precision change is not attributed to the adapter. No gradient updates are authorized by an unexplained training-loss improvement; promotion still requires matched cutoff quality or a material tied-quality time reduction and later four-L4 confirmation.

`opencode_compact_policy.py` supplies the learner view shared with the intended compact inference policy. It includes only demonstrations, previous code and previous training feedback in the user message. The teacher's corrected code, new verifier result and post-hoc explanation are target-only. A sentinel-based test verifies this boundary. The teacher summarization request itself must never be used verbatim as an SFT input because it intentionally contains the corrected program.

Training implementation, aligned dataset assembly, tokenizer/loss-boundary auditing and the compact inference evaluator remain pending. Partial programs are retained as potential repair inputs; they are not treated as successful final SFT targets. If the initial data lacks sufficient tasks or genuine non-stub repairs, expand from the frozen training pool or collect validated repairs rather than train a nominal gate on inadequate data.

## Compact corpus and tokenizer tooling staged

`build_opencode_compact_sft.py` now assembles learner messages from hash-bound requests, independent executable rechecks and frozen explanation reports. It admits only full-demonstration-pass targets from the training pool, rejects duplicate transitions, weights each task equally, and counts genuine repairs separately from replacing the initial stub. The frozen 12-task/four-repair minimum controls admission to tokenization. Teacher explanations remain post-hoc and their semantics are not independently verified.

`tokenize_opencode_compact_sft.py` validates the pinned tokenizer and model metadata without loading weights. It requires exact rendered and tokenized prefix agreement, masks the entire learner input, includes assistant termination in loss, rejects overlength examples without truncation, and records deterministic halfway/final update numbers before training. Five focused tests passed across learner target separation, corpus assembly, loss boundaries and truncation rejection. The real tokenizer audit awaits the completed corpus; passing these tests does not mean that audit has run.

Both tools and their dependencies are staged at `/home/ubuntu/arc2026-staged/opencode-compact-training-support-20260904`; the staged `SHA256SUMS` digest is `11a722d81419172643ee50885b09950128ebfe03b0cc06d98c7b88810b72f365`. Both command-line entrypoints import successfully on GH200. At this check, collection16 had nine completed task records, the GPU reported 93% utilization, and the explanation queue was still waiting. Gradient training and the compact matched-budget evaluator remain pending.

## Bounded trainer and automatic admission queue

`train_opencode_compact_lora.py` implements the frozen rank-8 BF16 LoRA with one deterministic epoch capped at 32 updates, task-balanced assistant loss, a longest-sequence forward/backward probe before optimizer updates, finite loss/gradient checks, halfway/final adapter saves, and a three-hour training bound. It recomputes the real tokenizer output and loss masks before loading weights and refuses launch when an existing GPU compute owner is present. Seven focused tests passed; no gradient update has yet run.

The real GH200 runtime imported successfully: Torch 2.7.0, Transformers 5.16.0.dev0, PEFT 0.20.0. The old reference-tokenizer path was absent; the tokenizer mounted by the active server matched all three pinned tokenizer hashes. A live synthetic-only CPU tokenizer smoke passed with 25 input tokens and 19 assistant tokens, without loading model weights. This also exposed an overly strict inherited EOS check: the BF16 architecture config uses endoftext (248044), while the tokenizer uses im_end (248046). The snapshot generation config explicitly includes both. The compact tooling now validates the effective generation mapping without changing source model files; its generation-config digest is `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e`.

To minimize GPU idle time, `arc-opencode-pro-compact-training-20260904.service` is active with PID 960344, waiting for the explanation service. It immediately assembles the corpus, checks frozen admission, tokenizes eligible data, and starts bounded training only after those checks succeed. Insufficient data produces `NEEDS_MORE_VERIFIED_DATA` without training; the next action is further collection in the frozen pool. The pipeline root is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_compact_training_pipeline_20260904`. The updated support manifest digest, including trainer and live smoke receipt, is `1c654c81e2089ff298ef3f022bcc81d55c08c298abc4c4d76e4cc72637fff305`. Collection16 had 13 completed records when this queue was launched. Training, matched evaluation, student work and deployment confirmation remain unverified.

## Conditional collection to avoid an idle data gap

`prepare_opencode_frozen_collection.py` prepared positions 20–35 of the original pool without recomputing exclusions or changing reserved IDs. The source challenge hash and reference-bundle manifest were checked, query outputs were omitted, and the production panel loader validated the result. The new bundle digest is `8e1da246511fdf1d765981dc2a43ccfa0cf977335c466f10f26884e7979fdb01`; remote checksum verification passed at `/home/ubuntu/arc2026-staged/opencode-pro-collection-next16-20260904`.

`arc-opencode-pro-collection-next16-20260904.service` is active, PID 960910, waiting for the training pipeline. It starts collection only after a successful pipeline exit with `NEEDS_MORE_VERIFIED_DATA`, and checks for an idle GPU before launching. It skips collection if training was admitted. The next batch keeps the existing c8/4200-second collection policy and starts its publication observer before inference. Its output root will be `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_collection_next16_20260904`. At this check, the current collection had 14 returned task records, including a malformed-output error for 780d0b14; this is not counted as verified training success.

## Compact evaluator and completed collection

`run_opencode_compact_policy.py` implements the c4 compact JSON policy, up to two repairs, 8192 output tokens, disabled hidden thinking, training-only sandbox feedback, and immutable proposal/response/verifier artifacts. It accepts an external start timestamp taken before model loading, reserves 60 seconds of the 3600-second budget for host finalization, ends every model conversation before executing query inputs, and preserves timestamped submission snapshots. It does not read query labels. Deployment launchers and matched base/adapter/champion scoring remain to be connected; this implementation alone is not an evaluated model result.

Two CPU-only synthetic end-to-end smokes ran on GH200 using a local mock model endpoint and the real isolated execution runtime. The first finalized all 16 identity tasks. The second forced an incorrect constant proposal followed by a valid repair: exactly 16 proposals and 16 repairs were observed, all 16 tasks finalized correctly, and every delivery followed generation freeze and preceded the cutoff. Its receipt is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_compact_evaluator_repair_smoke_20260904/receipt.json`. The evaluator bundle is `/home/ubuntu/arc2026-staged/opencode-compact-evaluator-20260904`, manifest digest `47080357cbd1215b15a269a17e2e71113f62c0f349f523c51753a0ea91d3fa44`.

Collection16 completed successfully, including corpus postprocessing. It filled 15 of 17 first-query slots and no second slots; these are output availability counts, not correctness scores. Compaction extraction prepared 16 transitions across 15 tasks. Independent recheck found 15 full demonstration passes and no input mutation. One 780d0b14 transition was rejected because two demonstration executions returned ragged grids. The explanation generator now retains an explicit rejection record for that transition while sending only independently eligible transitions to the teacher. Request identity and exact ID coverage remain required, and the rejected row cannot become an SFT target. Three focused response/eligibility tests passed. The update was staged while the pilot explanation generation was active, before the queued collection explanation invocation; original requests and rejection reports remain unchanged.

## Repair shortfall and second pipeline queued

A direct audit of the extracted requests found zero non-stub repairs in the pilot and one in collection16. The maximum available repair count is therefore below the preregistered minimum of four even before explanation-format filtering. No threshold was relaxed. The pilot explanations completed with four accepted formats and zero rejected formats; collection16 explanations are running.

`arc-opencode-pro-next-compaction-training-20260904.service` is active with PID 965220. It waits for the conditional next collection, skips itself if that collection was unnecessary, otherwise extracts/rechecks its transitions, generates eligible explanations, and assembles the combined three-source corpus. It then tokenizes and launches the same bounded trainer only if the unchanged admission gate passes. If data is still insufficient it records that state without gradient updates. The second pipeline root is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_compact_training_pipeline_next16_20260904`. This queues the work after collection to reduce idle time; it does not establish training or evaluation success.

## Development bundle and BF16 arm launcher staged

`prepare_opencode_compact_development.py` froze the original 16 development IDs with 17 query inputs, preserving the source/split hashes and excluding query outputs. The bundle is training-ineligible and disjoint from the training pool and confirmation IDs. Its digest is `f08d67544325c65edb8c6a9390cf9d64faa1a31dcb81cd4485678c0972aedb16`; remote checksum verification passed at `/home/ubuntu/arc2026-staged/opencode-pro-compact-development-20260904`.

`run_opencode_compact_bf16_arm.sh` is staged and shell-syntax checked. It starts the global budget before server creation/loading; uses the existing vLLM image, read-only model/adapter mounts, BF16, four concurrent sequences, rank-8 LoRA support for both arms, and identical compact policy settings; captures container and adapter identities; and stops only its unique arm container on exit. An existing GPU compute owner prevents launch. It has not been launched or runtime-validated with real BF16 inference. The frozen original-champion comparison, checkpoint selection and later escalation/handoff arms remain required; staging this launcher does not satisfy those comparisons.

## First admission result and next batch started

The first assembled corpus contains 12 rows across 12 tasks and zero admitted non-stub repairs. Its status is `NEEDS_MORE_VERIFIED_DATA`; no gradients ran. Collection16 explanations accepted nine formats and rejected seven entries: six nonterminal completions and the independently rejected ragged-grid transition. The original reports and request/response bodies remain frozen. The conditional next collection started automatically at 2026-09-05T02:05:06+00:00; a live check showed 100% GPU utilization.

Before any next-batch explanations, the post-hoc summarizer policy was revised to `posthoc_json_thinking_disabled_v2`: the same target-only explanation request, schema, 250-word cap and 8192-token completion bound, with hidden thinking disabled. Six previous attempts exhausted the completion budget before a terminal response; this revision addresses summarization overhead without changing learner admission, training settings or holdout handling. It does not retroactively validate rejected explanations or claim a model-quality gain. The two summarizer tests passed after the change. The staged script will be used by the queued next-batch pipeline.

`run_opencode_champion_arm.sh` is now staged and syntax-checked for the original NVFP4 OpenCode comparison. It preserves the collection's teacher/search settings at the frozen development concurrency of four, starts the budget before loading, computes remaining time after startup, records HTTP traffic, and observes coherent publications from the beginning. It performs no training corpus extraction from development tasks. No champion comparison has run yet.

## Snapshot cutoff scorer validated on synthetic evidence

`score_opencode_cutoff_snapshots.py` checks every listed compact/champion arm is frozen before reading labels, validates snapshot hashes and task/query coverage, and scores the latest observed snapshot at 600-second intervals through the 3600-second global cutoff. Task-macro correctness weights tasks equally despite differing query counts. The external global start includes loading time. This is a conservative availability curve, not an exact reconstruction of publication instants; protocol audits and paired advancement remain separate.

A focused test passed for startup-inclusive cutoff exclusion, unequal query-count weighting and malformed query manifests. The scorer also ran against the real synthetic repair-smoke artifacts on GH200: all 16 synthetic identity tasks scored correctly at all six cutoffs. The receipt is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_compact_evaluator_repair_smoke_20260904/cutoff_score_smoke.json`. No real development or confirmation labels were opened for this check, and no real model-quality result is available yet.

## Bounded explanation recovery queued

The summarizer now supports an explicitly separate recovery run that verifies the original manifest, exact requests/recheck identities, model ID and complete transition set; copies accepted response/result bytes unchanged; and regenerates only independently eligible rejected formats. Three tests passed, including byte-preserving reuse and exclusion of failed executable targets. This is one recorded v2 recovery of the six nonterminal collection16 explanations, not an unbounded retry loop or program-search rerun.

The old next-compaction queue was verified to be PID 965220 sleeping on collection, with no output directory yet, and stopped before it acquired any GPU work. It was replaced by `arc-opencode-pro-next-compaction-training-v2-20260904.service`, PID 971496. The live collection unit remains active and untouched. The replacement processes next16, then recovers the six older explanation formats while its owned teacher server is already loaded, and uses the new versioned explanation root in combined corpus assembly. Original accepted and rejected artifacts remain preserved. The recovery root will be `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_collection16_compact_explanations_v2_20260904`.

The recovery implementation is staged at `/home/ubuntu/arc2026-staged/opencode-explanation-recovery-v2-20260904`, manifest digest `ecd0c093e3c4c4603f24c594c6e904280aab0198bfe2dee94686ab3f6c99cc30`. Admission, tokenization, memory probing and matched evaluation requirements are unchanged. At this check, next16 had one returned task and eight active model requests.

## One student selected and NFS staging started

The selected 4–8B student is the post-trained `Qwen/Qwen3.5-4B`, pinned to revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Selection is based on the available Qwen3.5 runtime path and ordinary text/program interface, before any student ARC result; this is not a model sweep or an empirical performance claim. The official model page is https://huggingface.co/Qwen/Qwen3.5-4B . A local inventory also found Spark-X2.5-4B, but its distinct custom architecture was not selected for this single-student program.

`stage_opencode_student_snapshot.py` streams the pinned public snapshot directly into mounted GH200 NFS, with declared-size checks, SHA256 verification for LFS content, git-blob checks for small files, and a completion receipt only after every file verifies. It does not stage weights on the workstation SSD or use the GPU. The declared two weight shards total 9,319,828,096 bytes. The destination is `/lambda/nfs/east-3/arc2026-drm/models/Qwen3.5-4B-851bf6e8-opencode-student-20260904`.

Staging started under `arc-opencode-pro-student-stage-20260904.service`, PID 973185, with reduced CPU/I/O priority and a two-hour bound. The first six metadata files verified successfully; weight staging was still active at this check. Student training/evaluation remain after the 27B gate. Next16 collection remained active and had ten returned task records, so this preparation did not take the GPU away from collection.

## Real accepted-example tokenizer diagnostic

All 12 currently admitted-as-examples rows were tokenized with the actual pinned served tokenizer in a CPU-only diagnostic. Exact prefix/loss boundaries passed, no row was truncated, maximum length was 6,164 tokens, and total assistant target length was 11,018 tokens. Model weights were not loaded. The result is explicitly `TOKEN_BOUNDARIES_PASS_DATA_NOT_ADMITTED`: the unchanged repair-count gate still prevents training. Receipt: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_compact_training_pipeline_20260904/tokenization_diagnostic.json`; source corpus manifest digest `625156bc09db2009499c431dd8c15253c5bc99b2b2590574369d6cb9352da4ad`.

The student snapshot service exited successfully at 2026-09-05T02:17:11 UTC after verifying all files during download. Its completion receipt and a follow-up file-size check establish completed NFS staging, not student runtime or model quality. No student inference or gradient update has run.

## Post-training comparisons queued

`arc-opencode-pro-development-arms-20260904.service` is active with PID 974431. It waits for successful next-pipeline training, verifies completed update/checkpoint counts against the token audit, then runs two replicates in a frozen order: compact BF16 base, original NVFP4 champion, and each of the at most two saved adapter checkpoints. Every arm gets its own startup-inclusive 3600-second budget and output root; no labels are read by this queue. An insufficient-data marker skips the adapter comparison rather than treating an absent adapter as evaluated. The root will be `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_development_arms_20260904`.

The champion launcher now preserves budget-expired runs as frozen generation outcomes, recording exit code 124 while retaining observed pre-cutoff snapshots; unexpected nonzero errors still stop the queue. This avoids confusing an ordinary global cutoff with a model/runtime failure. The changed shell scripts passed syntax checks and were staged before any real comparison launched. Actual BF16/LoRA serving compatibility remains to be demonstrated at launch.

Completed student staging contains 9,342,907,469 total verified bytes. Its `SNAPSHOT_COMPLETE.json` digest is `76656cbb063b1678442948c859afb80e78d894a70a2a5fa12789a06d7255f85c`; staging took 103.46 seconds and used no GPU.

## Paired selection gate implemented

The cutoff scorer now rejects comparisons with different challenge-content hashes, unexpected completion contracts, or invalid replicate indices, and records startup-inclusive observed completion time separately from budget-capped time. It passed a rerun against the frozen synthetic smoke artifacts; no real evaluation labels were used.

`select_opencode_compact_checkpoint.py` implements the preregistered two-replicate gate against both compact base and original champion. A pooled improvement cannot hide a loss in either paired replicate. Tied correctness requires at least 15% lower mean observed completion time against both controls. Nonfinite/invalid metrics, incomplete arm mappings and wrong replicate ordering are rejected. A separate completed protocol audit must bind the exact score-file hash; scoring alone cannot select a checkpoint. Three focused scorer/selection tests passed.

The selector can choose at most one of the two saved checkpoints and explicitly leaves confirmation, four-L4 validation and promotion incomplete. No real checkpoint has been selected, because training, paired generation and independent protocol audits remain pending. At this check next16 had 14 returned task records and was still active.

## Actual failed-program repair seeds prepared

`prepare_opencode_failed_program_seeds.py` extracts failed, non-stub programs from hash-verified training compaction requests. It preserves demonstrations and the original failure feedback, deduplicates source states, excludes reserved/excluded task IDs and states already followed by a successful repair, and never creates synthetic code corruption. A focused test checks that starter stubs are excluded while actual failed implementations remain available.

Applied to the completed pilot and collection16, it prepared two unresolved seeds: a 780d0b14 program passing one of three demonstrations and a c35c1b4c program passing two of three. One already-repaired failed state was excluded. The output is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_failed_program_seeds_initial_20260904`, seed JSONL digest `050cded488fdd3550d1f1acf2413a8c3095316a9d788fea541d8dd118017c8ea`. These are `PREPARED_NOT_RECHECKED`, not repaired targets or approved training examples. Fresh execution and targeted teacher repair remain required. The purpose is to address a repair-specific data shortfall rather than repeatedly collect only successful first proposals.

## Targeted repair collection implemented and queued conditionally

`collect_opencode_targeted_repairs.py` freshly verifies each seed's failure, supplies only demonstrations/previous code/training feedback to the teacher, and allows at most three attempts per seed with two concurrent requests and a 30-minute generation budget. It preserves raw requests, responses, programs and verifier results. A retained target must pass the detailed demonstration verifier and independent strict verifier with no input mutation; it is still exported as unapproved pending the normal independent recheck, explanation and admission chain. A mock-teacher smoke passed on GH200 using real Bubblewrap execution and no GPU: the failed constant program was reproduced, repaired, and verified, with no query inputs available. Receipt: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_targeted_repair_synthetic_smoke_20260904/run/COLLECTION_COMPLETE.json`.

`arc-opencode-pro-targeted-repair-training-20260904.service`, PID 978622, waits for the next compaction/training pipeline. It runs only on an explicit data-shortfall result, builds seeds from all three completed request sources, collects/rechecks repairs, generates their compact explanations, and assembles the combined corpus. It launches the same frozen trainer only if admission passes. Its root will be `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_targeted_repair_pipeline_20260904`.

`arc-opencode-pro-development-after-repair-20260904.service`, PID 978628, waits for successful targeted-repair training and then runs the same paired comparisons in a separate root. If no training completed, it skips comparison. Both queues were confirmed active; the original collection and its compaction queue were not interrupted. No real targeted repair or gradient update has yet run.

## Combined admission and independent protocol audit

Next16 compaction and collection16 explanation recovery completed. The combined corpus contains 26 rows across 26 tasks and three admitted non-stub repairs, so it remains `NEEDS_MORE_VERIFIED_DATA`, one repair short of the frozen requirement. No threshold was relaxed. The original post-training comparison queue skipped itself, and the targeted-repair pipeline became active automatically.

`audit_opencode_comparison_protocol.py` now supplies the separate mechanical audit required by checkpoint selection. For compact runs it checks training-only learner input fields, demonstration identity, policy settings, response/program hashes, equality with frozen candidate records, strict training verification and post-generation query timing. For champion runs it checks the existing production protocol-audit records and query-index structure. It binds the score-file hash and rechecks scored artifact identities while explicitly avoiding the solutions file. It does not prove rule generality.

The audit passed against the synthetic forced-repair run's 32 requests and 32 candidate records with no failures. A negative test rejected query-output fields in learner input. Four protocol/scorer/selector tests passed. The synthetic audit receipt is `/lambda/nfs/east-3/arc2026-drm/runs/opencode_compact_evaluator_repair_smoke_20260904/protocol_audit_smoke.json`. No real checkpoint comparison or promotion has occurred.

## Weight-free trainer compatibility checks

The installed training runtime constructed the 27B architecture on PyTorch's meta device without loading model weights: 27,356,728,560 parameters. The selected LoRA target leaves are down_proj, gate_proj, in_proj_a, in_proj_b, in_proj_qkv, in_proj_z, k_proj, o_proj, out_proj, q_proj, up_proj and v_proj. Read-only inspection of the installed vLLM Qwen3.5 implementation confirmed its SupportsLoRA base and fused mappings for q/k/v, gate/up, GDN qkv/z and b/a projections. This is source/configuration compatibility evidence, not proof of adapter serving.

The actual PEFT wrapper also constructed on the meta device with the frozen rank-8 settings: 58,363,904 trainable parameters in 992 tensors, no trainable vision parameters, and gradient checkpointing enabled. Receipts are `/home/ubuntu/arc2026-staged/opencode_compact_27b_meta_check_20260904.json` and `/home/ubuntu/arc2026-staged/opencode_compact_27b_peft_meta_check_20260904.json`. The GPU forward/backward memory probe remains required before optimizer updates. At this check the live targeted collection had produced three strictly verified repairs; compaction/admission had not yet completed.

## Admission passed and first optimizer update verified

Targeted repair collection finished with five independently passing targets. Following independent recheck and explanation filtering, the combined corpus passed admission with 28 rows across 28 tasks and five genuine repairs. Its actual tokenization audit passed with maximum length 10,069 and no truncation. The deterministic schedule contains 14 optimizer updates, with checkpoints at updates 7 and 14.

The actual GH200 longest-sequence forward/backward probe passed before optimizer updates: 75,444,996,096 peak allocated bytes, finite loss 0.4233584 and gradient norm 0.5605399. The first optimizer update was subsequently observed in the live service journal at 2026-09-05T02:44:36 UTC, with finite losses and gradient norm 0.3715068. This establishes that 27B compact-trajectory LoRA training has started; it is not evidence of a development-quality improvement. Training and evidence root: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_targeted_repair_pipeline_20260904`.

The single-student protocol is frozen in `opencode_pro_4b_student_gate_20260904.json` before student inference/training. It pins the 4B snapshot/tokenizer, one rank-16 low-dose LoRA, the same frozen admitted corpus, two paired development replicates, fresh teacher-text handoff accounting and bounded selective escalation. Student GPU work remains after the 27B gate; conditional handoff success must include teacher and model-switch costs before latent communication is considered.

## First checkpoint saved; inference tokenizer alignment corrected

Training reached update 9 and checkpoint 7 was saved with its receipt; the adapter weight file is 233,605,480 bytes. The final update/checkpoint and development results were still pending at this check.

A pre-launch audit found that the BF16 model snapshot's bundled tokenizer files differ from the pinned NVFP4-served tokenizer used for training. Before any comparison directory existed, both BF16 base/adapter launch paths were changed to mount and explicitly select the exact training tokenizer, with all three pinned file hashes checked and recorded. The BF16 model weights and training run were unchanged. This prevents a tokenizer/template switch from confounding the paired comparison.

A separate CPU-only student tokenization diagnostic passed on the same 28-row admitted corpus: maximum sequence length 10,069, total assistant target tokens 26,300, and zero truncation. It verifies the 4B snapshot and all tokenizer files against the frozen student plan. Receipt: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_student_tokenization_diagnostic_20260904.json`; corpus manifest digest `b8910afbcefe57b6c875e485e370f563622b4ece83e6805f74020c78b59fb81d`, student plan digest `9335c5d4922f7e5f35dbedad89acc24f411261f8b2f7e655ae7f0c35521daec7`. No student model weights were loaded and no student GPU work began.

## 27B training complete; student preflight complete

The 27B trainer completed all 14 updates. The final update elapsed time was 479.37 seconds, and peak allocated memory remained 75,444,996,096 bytes. Checkpoint-7 weight SHA256 is `e2869036e7cdbf870ecdff12c43bdc665d88ef3102ef94f91b8ed31f0d79450c`; checkpoint-14 weight SHA256 is `a66964f8672135891401775d2b66d6e46e45f4607676b7b08d7332dd3f82b1ea`. The paired development queue automatically began loading its first BF16 base arm in container `opencode-compact-8643ecdca901`. Model weights loaded successfully and compilation/warmup proceeded; no correctness score was available at this check.

A separate student bundle was prepared without replacing the running teacher bundle. `prepare_opencode_student_corpus.py` binds the exact first-admitted teacher corpus to the frozen student plan and copies training JSONL bytes unchanged. The full student tokenizer audit passed (28 rows; maximum 10,069 tokens; 26,300 assistant tokens; no truncation), and the student's trainer `--preflight-only` passed with checkpoints 7 and 14. Roots: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_student_corpus_20260904` and `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_student_tokens_20260904`.

The 4B snapshot has no generation_config.json. Its tokenizer explicitly maps im_end to 248046 and endoftext/padding to 248044. The student audit therefore records `explicit_generation_override_required: true` with both EOS values and padding 248044; the student serving launcher must use that override. No source model files were changed. Four tokenizer/training tests passed, including the missing-generation-config case. Student GPU work remains unstarted.

## Scoring watcher and gated student continuation

The first BF16 base arm froze and host-finalized after 523.32 seconds including startup, delivering three demonstration-verified candidates. This is delivery evidence only; no development query labels have been opened. The original OpenCode champion arm started next. A live GPU check showed 89 percent utilization and 80,404 MiB allocated.

Local user service `arc-opencode-pro-27b-gate-watch-20260904.service` is running (observed PID 3539455). It waits for successful completion of all eight 27B arms, archives results under `/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904`, then runs frozen scoring, independent protocol auditing, and checkpoint selection. Only after those finish does it copy a small `27B_GATE_COMPLETE.json` receipt to GH200. The local scoring bundle is `eval_out/opencode_pro_27b_scoring_bundle_20260904`; its protocol-audit CLI import was checked successfully. Query labels stay local.

Remote service `arc-opencode-pro-student-alone-20260904.service` is running as a waiting queue (observed PID 993766), using `queue_opencode_student_alone.sh`. It requires the completed 27B scoring receipt, successful generation service exit, and an empty GPU before student training. It then runs the preflight-approved 14-update student training and two replicates of base/checkpoint-7/checkpoint-14 alone. The student launcher explicitly sets both EOS tokens and verifies the three tokenizer hashes. These queues do not declare promotion. Text handoff, selective escalation, reserved confirmation, and actual four-L4 validation remain outstanding. Both shell launchers passed syntax checks; student GPU work has not started.

## Text handoff implementation and CPU verification

The separate handoff bundle `eval_out/opencode_pro_text_handoff_bundle_20260904` (SHA256SUMS digest `71c4fa1d545dc3d4f22ad6dda018fb9618113c0c91f99357587a4bb88e79133c`) is staged on GH200. It does not replace the active 27B or student-alone bundles. A fresh BF16 teacher receives at most 900 seconds including loading and freezes its programs without executing query inputs. Only rule/evidence from strictly demonstration-verified programs passes to the 4B base student; corrected teacher code is omitted. Teacher provenance and text are revalidated when loaded. Both model loads and the switch use one original 3600-second clock.

Seven focused tests passed. A CPU-only real-sandbox smoke at `/lambda/nfs/east-3/arc2026-drm/runs/opencode_text_handoff_cpu_smoke_20260904` passed 32 synthetic requests across 16 teacher and 16 student tasks: zero teacher query executions, 16 text handoffs, 16 valid student deliveries, and a shared deadline. This verifies orchestration and input scope, not model effectiveness or actual GPU switching. The paired GPU handoff queue is waiting in `arc-opencode-pro-text-handoff-20260904.service` (observed PID 995604); it starts after successful student-alone comparisons. Independent combined student scoring/protocol auditing, selective escalation, confirmation, and four-L4 validation are still required.

## Independent handoff audit and selective merge primitives

The independent two-phase audit passed the real-sandbox synthetic run: both sets of 16 requests/candidates were clean, with source hashes, teacher query-execution checks, student handoff identity, and shared-clock checks. Frozen audit bundle SHA256SUMS digest is `e7251a5ef354cd795a17ab4ca675add2582545276c0c91fe3fcc44cfc60e8827`. Service `arc-opencode-pro-handoff-audit-20260904.service` is waiting (observed PID 996547) to audit both real handoff replicates after they freeze; its success marker cannot be emitted if either audit fails. Eight focused audit/selection tests passed.

`opencode_selective_escalation.py` now implements label-free routing of both-missing and missing-second slots, rejects teacher results outside the unresolved task set, and merges only valid distinct outputs into missing slots. Two tests passed, including immutable preservation of complete and partially filled student outputs. This is a routing/merge primitive, not a running escalation experiment; the bounded student phase, teacher launch, combined publication snapshots, and paired escalation evaluation still need integration.

## Frozen student scoring continuation

Local user service `arc-opencode-pro-student-gate-watch-20260904.service` now waits for the successful remote handoff audit service. It archives standalone and handoff evidence on 8T, reuses the frozen original champion controls, and scores all ten paired arms only after they are frozen. It verifies archived relative handoff source hashes before auditing student input, then selects between exactly checkpoints 7 and 14 for the standalone escalation policy. Fresh text handoff is assessed separately against both controls. An unclean protocol prevents escalation selection; no eligible adapter falls back to the base student. This receipt does not promote a model or launch latent training.

The frozen local scoring bundle is `eval_out/opencode_pro_student_scoring_bundle_20260904`, SHA256SUMS digest `e504340b1940c4a60559138e3361806160d6c586c69314e9fe1c08d377937070`. Four focused archive/selection tests passed, including altered archived evidence and mismatched replicate rejection. No student correctness scores have been produced at this point. The live 27B comparison service remained active.

## Bounded escalation phase preparation

The local compact evaluator and student launcher now support a 1200-second student phase with host finalization inside that phase deadline. Existing frozen bundles were not replaced. `prepare_opencode_escalation.py` checks the phase clock, frozen publication hashes, and exact final submission before producing a teacher task subset based only on missing valid slots. It rejects late completion and changed final outputs. Four focused tests passed. A separate `run_opencode_escalation_teacher.sh` retains the original OpenCode search settings, accepts the routed task subset, and subtracts both student work and teacher loading from the original shared 3600-second clock; shell syntax passed. These new escalation components are local and not queued yet. Combined publication observation, end-to-end sandbox verification, and paired execution remain outstanding.

## Cascade publication tracking

`observe_opencode_escalation.py` now writes immutable combined snapshots and cutoff receipts, preserving every valid student slot. Teacher baseline placeholders are excluded: only completed records with prediction source fields and exact published-value agreement may fill holes. Each teacher observation retains the matching records and submission bytes for later audit. Late snapshots receive no scoreable receipt. Five focused observer/routing/merge tests passed. `run_opencode_escalation_arm.sh` connects bounded student generation, routing, observation, and original OpenCode escalation under one clock; syntax passed. These components still require the full synthetic orchestration smoke and GPU staging before they are run as an experiment.

## Escalation CPU smoke and conditional queue

GH200 CPU smoke `/lambda/nfs/east-3/arc2026-drm/runs/opencode_escalation_cpu_smoke_20260904` passed the real student sandbox verifier on 16 synthetic tasks, routing, and the cascade observer. Eight synthetic completed teacher records filled eight second slots while all 16 student first slots remained intact; unrecorded baseline placeholders were ignored. Two scoreable snapshots were recorded within the shared deadline. This smoke does not verify actual teacher inference or GPU switching.

Frozen escalation bundle SHA256SUMS digest: `3466e8c2d3e20ec7d6c1512abe2e31cf8fef462f0756e62910a91a3d18a065ad`. Service `arc-opencode-pro-selected-escalation-20260904.service` is now waiting (observed PID 1001683). It requires a completed, protocol-clean student selection receipt and an idle GPU, then runs two paired cascades using the selected standalone student. No escalation GPU run has started. Cascade-specific offline scoring and independent auditing remain to be integrated before interpreting its results.

## Cascade scorer and independent reconstruction audit

The offline scorer now accepts completed cascade arms and scores only immutable receipts at the original startup-inclusive cutoffs. The cascade audit reconstructs each merged snapshot from frozen student predictions and coherent teacher records, rechecks routing and production teacher protocol flags, and requires final-submission agreement. A negative check on the real student/synthetic teacher smoke rejected the synthetic teacher records precisely because they lack production protocol audits; its student audit passed. This prevents a delivery smoke from being treated as advancement evidence. Five focused scoring/observer/archive tests passed, including a 1300-second prediction that scores zero at 600/1200 seconds and becomes available at 1800 seconds. These scoring/audit changes are separate from the running frozen generation bundles. The final cascade scoring watcher and paired advancement decision remain to be wired.

## Cascade scoring watcher active; first adapter comparison loading

Local user service `arc-opencode-pro-escalation-gate-watch-20260904.service` is waiting (observed PID 3553098). It archives both completed cascades on 8T, compares them with the selected standalone student's full-budget runs and the original champion controls, audits reconstructed publications, and applies the same paired quality/time criterion. Frozen scoring bundle digest: `553359534e92d760bab95358b293c79db4cf22d134758916aa325c4dac179362`. Three focused selection/scoring tests passed. The result will remain unpromoted pending reserved confirmation and actual four-L4 checks.

The first original champion arm finished, and the existing development service automatically moved to checkpoint-7 replicate 0. Its container `opencode-compact-86935dbdda20` loaded 50.35 GiB of BF16 model weights and entered compilation. Adapter request execution and correctness are still unverified at this check; no labels have been opened.

## Confirmation procedure frozen and 27B fallback scope restored

`opencode_pro_confirmation_gate_20260904.json` is frozen before development scoring (SHA256 `b60ae834a8d6e1c340b0e2ae437783d4f117555dedbbc9651460762f317f0ea5`). It requires at most one eligible policy, selected by development correctness then time, before the original reserved confirmation panel is run. Confirmation and actual four-L4 comparisons retain two paired replicates, both controls, the shared global cutoff, and independent protocol audits. No eligible candidate means retain the champion; confirmation is not a model search.

Review of the original 27B plan identified its selected-checkpoint-plus-OpenCode-fallback arm as still required if a compression checkpoint qualifies. A separate conditional queue now covers that arm after the selected 4B cascade. It uses the already smoke-tested preservation/routing mechanism with a 1200-second 27B proposal phase and remaining-budget original OpenCode. Bundle digest `682b3c7b62019ec0a4fb8dd388701faa71cefde641e23db2d7af125a06677b6b`; waiting service `arc-opencode-pro-selected-27b-fallback-20260904.service`, observed PID 1005881. It records a skip if neither 27B checkpoint qualifies. Shell syntax passed; no fallback GPU work has begun. Its offline comparison remains to be wired.

Checkpoint-7 serving progressed beyond compilation: the dedicated container returned HTTP 200 completions with four active requests and roughly 163-170 generated tokens/second in observed log windows. This establishes live adapter-arm request execution, not correctness improvement.

## Conditional 27B fallback scoring connected

Local user service `arc-opencode-pro-27b-fallback-gate-watch-20260904.service` now waits for the conditional fallback queue. If no 27B checkpoint qualifies, it archives and verifies the matching original selection receipt and records a non-promotion skip without scoring. Otherwise it scores six frozen arms: two fallback replicates, the selected checkpoint's standalone replicates, and the original champion replicates, then applies cascade reconstruction auditing and the paired advancement gate. Both mapping branches passed a synthetic test. It uses the existing frozen cascade scoring bundle `553359534e92d760bab95358b293c79db4cf22d134758916aa325c4dac179362`. Final cross-program candidate freezing and reserved confirmation execution remain outstanding.

## Cross-program confirmation selection implemented

`select_opencode_confirmation_candidate.py` now requires terminal development evidence for the teacher, student, student escalation, and conditional 27B fallback stages. It revalidates score/audit bindings and scored non-label files, reapplies paired gates, retains at most one adapter from each training stage, and ranks eligible policies by pooled correctness, mean elapsed time, then policy identity. The preregistered confirmation-plan hash is pinned. Its output explicitly remains `CANDIDATE_CHOSEN_REQUIRES_POLICY_FREEZE` or `NO_DEVELOPMENT_CANDIDATE_QUALIFIED`; it cannot claim confirmation or promotion. Two focused tests passed, including rejection of a per-replicate regression despite higher performance on another replicate and changed score evidence. The selector has not run on real development results, and chosen model/runtime artifact freezing and confirmation execution remain outstanding.

## Reserved input preparation and selection watcher

The evaluator/scorer now support an explicit confirmation panel role while retaining the original split manifest unchanged. `prepare_opencode_confirmation_panel.py` verified the master split and source challenge hashes and prepared exactly 16 reserved tasks/17 input-only queries in `eval_out/opencode_pro_reserved_confirmation_inputs_20260904`. No query labels were opened and no confirmation model execution began. Tests reject source query labels and training/development ID overlap.

Local user service `arc-opencode-pro-confirmation-selection-watch-20260904.service` is waiting (observed PID 3557540) for all four development scoring watchers to finish successfully. Frozen selection bundle SHA256SUMS digest `cab8b5e398f991c4f251bb89b32f0415f98cae6caaa463d0e4dc926210228bd0`. It will write a candidate decision on 8T, not launch confirmation. Policy artifact freezing and confirmation launcher integration still remain.

## Confirmation role propagated through launchers

Local compact/student launchers read the explicit `EVALUATION_PANEL` marker and pass it to the evaluator. Original OpenCode and escalation teacher launchers now populate the correct `confirm_task_ids` field and use the harness `confirm` selector. Escalation routing and reconstruction audits preserve the same panel role. Existing remote development bundles are unchanged. Three focused tests passed, including execution of the launcher's panel-building code on a synthetic confirmation-only panel and bounded routing on both panel roles. Checkpoint-7 replicate 0 completed and the development queue advanced to checkpoint-14 replicate 0. Final policy artifact freezing, a confirmation bundle smoke, and conditional confirmation execution remain outstanding.

## Confirmation runtime synthetic smokes passed

Frozen `opencode_pro_confirmation_runtime_20260904` bundle digest `c74ce4dc07a2315b6948198a936cf21db6be2cda4adbc29e87dc1c541c05be5e` is staged on GH200. CPU-only synthetic runs passed in `/lambda/nfs/east-3/arc2026-drm/runs/opencode_confirmation_handoff_cpu_smoke_20260904` and `opencode_confirmation_escalation_cpu_smoke_20260904`. Handoff: 32 requests, zero teacher query executions, 16 valid student deliveries. Escalation: 16 real student sandbox verifications, eight synthetic teacher records filling second slots, all 16 student first slots preserved, and two cutoff receipts. Both student run manifests explicitly recorded `panel: confirmation`, with respective 3600/1200-second budgets. The tests generated their own synthetic tasks; no real reserved task was sent to a model. Actual policy freezing and selected-policy GPU confirmation remain outstanding.

## Policy artifact freezer implemented

`freeze_opencode_confirmation_policy.py` resolves each eligible policy to its candidate and matched control, verifies the uploaded teacher/student gates against the candidate decision, checks adapter weights/configuration against both evaluated replicates, checks pinned snapshot markers and tokenizer identities, and binds the confirmation/production runtime manifests plus Docker image IDs. Its receipt explicitly distinguishes previously verified base snapshot identity from rehashing every base shard; it does not claim to repeat a full base-weight integrity scan. Three recipe/selection tests passed, including matched standalone controls for cascades and rejection of unregistered policies. It has not frozen a real selected policy, because development comparisons are still running. Conditional freeze/launch coordination and confirmation scoring remain outstanding.

## Conditional confirmation generation connected

Frozen coordinator bundle SHA256SUMS digest `9d3c6ca73c415681d1a668040a118c321cd3859fe9bee73f0d5f489cba17aec3` is staged. A local decision-transfer service waits for successful final selection and atomically publishes the completed decision file on GH200. Remote `arc-opencode-pro-reserved-confirmation-20260904.service` waits for that file, records a skip if no policy qualifies, or freezes artifacts before running two paired candidate/control/champion replicates. It rechecks artifacts and image IDs before each arm and audits any handoff candidate. Two dispatch/recipe tests passed, and the shell coordinators passed syntax checks. These services are waiting; no real confirmation generation has started. Offline confirmation scoring, the actual four-L4 stage, and any conditionally justified latent experiment remain outstanding.

## Offline confirmation gate connected

Local `arc-opencode-pro-confirmation-gate-watch-20260904.service` is waiting for successful confirmation generation or an explicit no-candidate skip. It archives frozen evidence on 8T, verifies the policy receipt, scores the original confirmation IDs only after all six arms freeze, audits the appropriate compact/handoff/cascade path, and compares the candidate with both controls. Its final receipt distinguishes `CONFIRMATION_ASSESSED` from a skip and keeps four-L4 validation and promotion false. Five focused mapping/cutoff tests passed across compact, handoff, cascade, and skip cases. Frozen scoring bundle digest `fbfbb4bfd38fff2138a61d4d88d4226905c9a22376531c60e8e79cb872b2951c`. Actual results are still pending; no confirmation label file has been opened by this watcher.

## Integrated tests and first-replicate delivery evidence

All 45 related compact, training, selection, handoff, escalation, and confirmation tests passed together. The current development and downstream services were verified live; earlier failed collection attempts remain preserved separately. The comparison moved into replicate 1.

Frozen replicate-0 delivery evidence (not query correctness): base took 523.32 seconds, made 42 requests, and delivered three demonstration-verified candidates; checkpoint 7 took 677.06 seconds, made 48 requests, and delivered zero; checkpoint 14 took 711.08 seconds, made 46 requests, and delivered one. Each arm had eight explanation-cap rejections, plus some malformed outputs and HTTP 400 rejections. The base/checkpoint-7/checkpoint-14 arms produced 29/33/33 verifier-readable proposals with 3/0/1 full demonstration passes. These results do not justify claiming improvement. Remaining replicates and sealed host-side correctness scoring continue without changing the frozen policy.

## Context rejection diagnostic and existing hardware inventory

The corrected offline diagnostic `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_http400_context_diagnostic_v2_20260904.json` reconstructed all nine HTTP-400 requests from replicate 0 using the pinned tokenizer. Prompt lengths ranged from 8,352 to 10,179 tokens; adding requested 8,192-token outputs exceeded the 16,384-token context limit in every case. This supports a context-budget explanation, but original server error bodies were not retained, so it is not definitive attribution. No requests were resent or frozen settings changed. The initial diagnostic file is invalid: it counted a Transformers mapping's keys instead of token IDs. Version 2 explicitly requests and validates a flat token list; training tokenization already uses rendered text plus `tokenizer.encode` and is unaffected.

A read-only live Lambda `/instances` inventory on 2026-09-05 found one allocated instance: the current single GH200 at 192.222.56.189. No allocated four-L4 host was available in that account. Receipt: `opencode_pro_hardware_inventory_20260904.json`. No hardware was rented or altered. Actual four-L4 validation remains a separate unresolved resource/execution requirement if a candidate qualifies.

## Replicate-0 label-free protocol audit

Independent recorded-protocol checks passed for the completed base/checkpoint-7/checkpoint-14 arms: 42/48/46 requests and 29/33/33 parsed candidates, with no audit failures. All 17 original champion records reported clean production protocol audits. Receipt: `opencode_pro_development_after_repair_20260904/replicate0_label_free_audit.json` on GH200 NFS. These checks do not establish query correctness or turn malformed/rejected outputs into valid candidates. A bounded wait and fresh process/GPU check confirmed the second replicate remained live; no job was restarted.

## Kaggle four-L4 runtime reference verified read-only

The installed Kaggle CLI supports explicit accelerator selection. Read-only listing/pull/status calls identified the existing private `jcole75/opencode-l4-runtime-probe`, saved with `machine_shape: NvidiaL4` and terminal COMPLETE status. Its source only inspects runtime/hardware. Its downloaded hardware report records four NVIDIA L4 devices (23,034 MiB each), driver 580.159.04, compute capability 8.9, x86_64/glibc 2.35, and torch 2.10.0+cu128. The listing dates this probe run to 2026-08-25; it is historical runtime evidence, not current available capacity or candidate validation. Artifacts are under `eval_out/opencode_pro_kaggle_runtime_reference_20260904`. No notebook/dataset was published and no GPU run was started. The CLI quota command failed with a parsing error in both default and JSON-output attempts, so current quota remains unverified. The eventual selected policy still needs compatible x86 runtime/model packaging and an actual paired four-L4 run.

## Kaggle quota read restored without modifying the SDK

The quota CLI error was traced to `TimeDeltaSerializer._from_dict_value`, which expects a decimal point but receives valid zero-duration strings such as `0s`. Capturing the successful read-only quota response before deserialization produced `opencode_pro_kaggle_quota_20260904.json`: 216,000 GPU seconds allowed, 4,090.729365500 used, zero reserved, and refresh at 2026-09-12T00:00:00Z. This is about 58.86 reported hours remaining; it does not prove current L4 capacity or that all usage is free. The response reports pay-to-scale enabled. No SDK files, billing settings, notebook versions, or GPU allocations were changed. The GH200 champion replicate-1 process remained active at approximately 90 percent GPU utilization during this check.

## Existing L4 packaging is not equivalent to this experiment

Read-only source/metadata inspection of `jcole75/opencode-qwen3-8-l4x4-v23-coverage` confirmed `NvidiaL4`, offline execution, and its mounted runtime/GGUF datasets. It runs Qwen3.8-27B UD-Q4_K_XL through llama.cpp with four per-GPU servers, whereas the current compact adapters use BF16/vLLM. Its sandbox policy tries bubblewrap, Landlock, and hardened PRoot because Kaggle may block namespace creation. The current experiment requires its recorded training-only verifier and isolation contract. Therefore this notebook cannot serve as a drop-in validation or justify silently changing the selected policy's weights/runtime. A qualifying candidate needs explicit x86 model/runtime packaging and fresh sandbox admission on actual L4 hardware. Only source and metadata were read; prior task outputs/scores were not pulled. Reference files: `eval_out/opencode_pro_l4_packaging_reference_20260904`.

## 2026-09-05 04:54 UTC — 27B development gate completed

All eight teacher comparison arms finished successfully before local scoring opened query labels. The protocol audit marks all eight arms clean within its mechanical scope. At the 3600-second global cutoff, task points out of 16 for replicates 0/1 were: champion 15/14; compact BF16 base 3/1; checkpoint 7 0/4; checkpoint 14 1/2. Query hits out of 17 were respectively 16/15, 4/2, 0/5, and 2/3. Neither adapter qualified: both failed the preregistered per-replicate quality-regression gate. No 27B checkpoint was selected or promoted. This small development panel is not reserved confirmation or four-L4 validation.

Authoritative artifacts: `/media/jcole75/8T/arc2026-runs/opencode-pro-27b-development-20260904/{scores.json,protocol_audit.json,selection.json,27B_GATE_COMPLETE.json}`. Scores SHA256 `4e0512930868fa88117af3b31cf5b0fb74a8052abff14b1579ed9e29a1dbe809`; protocol audit SHA256 `6987e2c5996535c2c3a8647177e670d4841022aefd63370f2853922e713fb118`. The local gate watcher exited successfully and the queued 4B student training started on GH200 (student service PID 993766; training directory and log present; GPU memory 13674 MiB). Student, fresh text handoff, and selective escalation outcomes remain pending. Frozen downstream settings were not changed in response to these scores.

## 2026-09-05 04:58 UTC — 4B student training complete

The student completed all 14 updates; final recorded elapsed time was 236.203618 seconds and peak allocated GPU memory was 19,464,049,664 bytes. The longest 10,069-token forward/backward probe passed. Both checkpoints exist under `opencode_pro_student_alone_20260904/training/checkpoint-{7,14}/adapter/`. Independently read weight SHA256 values are checkpoint 7 `045443c6ae0d1a5d6cdf45fa6cbab4f4c79ed88d20d52866d34b10a11eeb9252` and checkpoint 14 `5a68aadeffe3ee268b74aa40630ac0c9789fc689c706c49889e020152eeb3fa4`. The queue advanced to loading the first student base evaluation in container `opencode-compact-06145b3dd2a5`. Training completion is not evaluation success; no student quality result exists yet.

## 2026-09-05 06:01 UTC — student and text handoff gate assessed

All six standalone student arms and both fresh teacher-to-student handoff arms completed, followed by successful independent handoff audits and local scoring only after generation froze. All ten comparison arms (including both champion controls) were protocol-clean within the mechanical audit scope. At the global 3600-second cutoff, student base and checkpoints 7/14 scored 0/16 task points and 0/17 query hits in both replicates. Fresh text handoff scored 1/16 task points (2/17 query hits) in replicate 0 and 0 in replicate 1. Champion controls remained 15/16 and 14/16 task points. Both adapters and handoff failed the preregistered per-replicate quality gate versus controls; no adapter was selected, no promotion occurred, and the latent prerequisite was not observed. The single small handoff gain versus the zero base does not meet the end-to-end gate.

Evidence: `/media/jcole75/8T/arc2026-runs/opencode-pro-student-development-20260904/STUDENT_GATE_COMPLETE.json`, `scores.json`, and `protocol_audit.json`. Score SHA256 `809358f731623b3b59892de609f6b9fee169db96b417d2e6f2524c8c21ad7df1`; audit SHA256 `527d74fbe1b01bfdf55fcd4fcaffe88faaf7cb5a97bcc1beb10806449cb6f8b9`. The frozen escalation policy selects the base student. Its first 1200-second student phase began loading in container `opencode-compact-6fd1b2b79638` under active service PID 1001683; selective escalation results remain pending. No downstream frozen settings were modified after scoring.

## 2026-09-05 07:12 UTC — selective escalation development gate passed

Both cascade replicates froze and the remote generation service exited successfully. Local scoring and protocol auditing then completed successfully. At the shared 3600-second cutoff, escalation scored 15/16 task points and 16/17 query hits in both replicates; champion controls scored 15/16 and 14/16 task points, with 16/17 and 15/17 query hits. Selected student standalone controls scored zero in both replicates. All six arms were protocol-clean within the mechanical audit scope, and scoring records labels opened only after all arms froze. Independently verified score SHA256 is `5dae630929f9860a507846234956d0f9e927b82427e0c411f03f95c103f08a85`; audit SHA256 is `570fd1a1862cebc212333167de4a0ef92a5e2c2f252d5cf186ab4dab51af3303`.

The cascade qualified through pooled correctness improvement (0.9375 versus champion 0.90625), not speed: its last observed delivery times were 2211.884 and 1953.864 seconds, versus champion 1590.861 and 1648.335 seconds. This is a small development-panel result, not established generalization or deployment superiority. The first cascade student produced no valid slots; the second preserved one valid slot and routed remaining holes without correctness labels.

The preregistered selector chose `escalation-selective-escalation`. Decision evidence is `/media/jcole75/8T/arc2026-runs/opencode_pro_confirmation_candidate_20260904.json`; development evidence is `/media/jcole75/8T/arc2026-runs/opencode-pro-escalation-development-20260904/`. The decision sender exited successfully. The reserved-confirmation service is active, with `DECISION.json`, `POLICY.json`, and `arms/` present under `/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_reserved_confirmation_20260904`. Reserved results remain pending. Actual four-L4 validation is still required before promotion; no promotion or latent experiment is authorized by this development result.

## 2026-09-05 09:59 UTC — reserved confirmation rejected escalation

All six reserved confirmation arms completed; the GH200 generation service and local scoring watcher exited successfully. At the startup-inclusive 3600-second cutoff, the frozen cascade scored 12/16 task points and 13/17 query hits in both replicates. The champion scored 13/16 and 14/16 task points (14/17 and 15/17 query hits); matched student controls scored zero. Cascade last observed delivery times were 2460.964 and 2484.705 seconds, versus champion 1985.083 and 2438.306 seconds. The paired assessment rejected the candidate for per-replicate quality regression. All six arms passed the mechanical protocol audit; the scoring receipt records labels opened only after all arms froze. This audit does not prove learned-rule generality.

Authoritative archive: `/media/jcole75/8T/arc2026-runs/opencode-pro-reserved-confirmation-20260904/`. Independently checked hashes: scores `f36e82a66211ffe47fd599cad2e6b5875496eadd6cba89e0b67621b526e48e27`; protocol audit `1d557999859a0e58f834b5c58237ea34c395b2661351aa34a8efc610180c52a2`; paired assessment `84e8599bef1f142dc1165969aa3887e41eee38d4947362fafe9fc348c3f4236a`; frozen policy `443f49ebd9dd84f38ccf4845724f0637f52930d00527af79293ab63dc87da44a`. `CONFIRMATION_GATE_COMPLETE.json` records CONFIRMATION_ASSESSED, paired_gate_passed=false, and promoted=false. The generic paired-assessment field confirmation_complete=false is not a missing generation run; the stage receipt records confirmation_executed=true.

Retain the original champion. The candidate does not advance to actual four-L4 validation, and no four-L4 success is claimed. The separate text-handoff gate failed, so the latent prerequisite remains unmet. No reserved-label-driven repair or rerun is authorized by this outcome; subsequent tuning requires a new disjoint research panel. A final requirement-by-requirement evidence audit remains before closing the research goal.
