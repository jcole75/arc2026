# Research continuation: September 10, 09:23 UTC

This goal turn made concrete progress: finalized and emailed medium seed09 (2/15), retired the paired medium branch, repaired and launched actual four-L4 v3, launched the GH200 outer-AIRV pilot, and queued its paired repeat. The goal is unachieved: no robust 6/15 half-time result, independent confirmation, or actual-L4 improvement has been established. Do not mark complete or blocked.

## Live GH200 and ready queue

Active: `opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_random15_20260910`. Controller1862362, dispatcher1862356, STARTED1789031812.0112145 (09:16:52 UTC). Global990s cutoff09:33:22 UTC, terminal shortly afterward. Actual remote argv verified `outer_airv`, cap2, concurrency15, xhigh CLI variant, context262144/output32768, six-step firstcandidate delivery, training-failure reasoning repair, no individual task timeout. All15 initial model requests observed. At09:23:06,15active0waiting,91%GPU,79034/97871MiB,KV31.30%. Runtime telemetry and LIVE_ADMISSION_RECEIPT saved locally. Plan47efe3df0bb589d6e566fcf3be2b53a4f829818c35b015adf5a643d068d0e46f; manifest77e29255a74d2f041c6b72f0b5c7cb5c1d832180cd40d3e63fb0845ccb5ba388; remote argvf4bedac1921ebce918055ad370045c2d115417f7d2e67ac5d40ebb44efe97f08.

Queued: `opencode_rlm27_first_candidate_outer_airv_max2_halfbudget_seed09_random15_20260910`. Dispatcher1865198 verified live waiting on controller1862362/TERMINAL. Plan d91af512ad452e8a1ab65589a7e77ea0e298c0e3b3412304cb23b7ac0d506b33; manifest04c7f78f2e6ef73f9d1ab33fc9c3885858f73d163d2603cb4963830d8a74702a; remote argvf72169553993b581dd2a881cc9a4150086b89dd42872328150b23ae2a74d8338. Source byte-identical to seed10 except policy sampling seed20260909. Paired repeats of the same exposed panel are not independent confirmation. No successor after seed09 yet.

Both observers running: `arc-rlm27-outer-airv-max2-host-score-20260910.service` and `arc-rlm27-outer-airv-max2-seed09-host-score-20260910.service`, poll30. Dashboard current pointer is active seed10. NEXT_EXPERIMENT and queue receipts bind seed09. Advance current pointer after actual seed09 STARTED.

The next-run preparation missed the prior terminal; the measured gap was342.0200703seconds (5.70minutes), preserved in LIVE_ADMISSION_RECEIPT. A duplicate scratch replacement stopped the agent's first preparation attempt; root then caught hard-coded single mode in both generation driver branches and corrected actual argv propagation. Root took over finalization and dispatch. This operational idle is not hidden in experimental runtime.

Only4 source files differ from frozen best firstcandidate control: fallback scheduler, ensemble inverse-view mapping, generation driver, and matched-policy argv builder. Solver/evaluator source is unchanged. Query input bytes and empty baseline are identical. The scheduler reuses freed endpoints on still-unverified tasks, at most2 independent samples/task (identity thenrot90), total15workers. Ranking uses training/source/coverage/votes only. No query scores or prior predictions are supplied. Candidate banking remains immutable checkpoints. Prepared source scripts saved outside frozen bundle in `_prepared/preparation_sources` with hashes; `PREPARATION_RECEIPT.json` is authoritative. Older OUTER_AIRV_PREPARATION.json is an intermediate receipt, not the final dispatch identity. Root finalizer `/tmp/finalize_outer_root.py`; deploy `/tmp/deploy_next_direct.py` already used for both runs, do not rerun. Durable seed09 preparer in scripts/prepare_opencode_first_candidate_outer_airv_seed09_20260910.py.

## Completed medium pair

Seed10:2/15 top1/top2,2tasks2queries,994.377264s,12,561,248 recorded tokens lower bound,344requests323usage21incomplete. Email1a08a8cc33c4470f sent this turn; receipt saved.
Seed09:2/15 top1/top2,2tasks2queries,994.979619s,7.2363points/hour,7,288,811 recorded tokens lower bound (6,823,463prompt465,348completion),240requests215usage25incomplete. Terminal1789031469.9911442. Strict finalizer verified full15/23 denominator and identical pre/postcutoff submission/records hashes. Email1a08a985d66cd991 sent with HTML/highlighted top2 PNG; receipt saved. Docs opencode_first_candidate_medium_paired_results_20260910.md. Paired2,2vs firstcandidate control5,2: no promotion, retire branch. Both medium seeds are in historical chart.

Important pending interpretation audit: medium wire explicitly sends `reasoning_effort=medium`, chat_template_kwargs enable_thinking=true/effortmedium. The active/control CLI is xhigh, but initial captured wire has reasoning_effort=None and chat_template_kwargs=None, max_tokens32000. Agent prepare_recovery_toolfirst is checking exact model template/config handling to determine whether medium changes effective behavior or is ignored. The observed scores remain valid; do not overstate reasoning-effort causality until that audit returns.

Host-only training verification calibration over control5/control2/medium2 returned tasks found all completed tasks training-verified/protocol-clean/correct; censored tasks remain unknown. Repeated exposed15 panel, not independent45tasks. Receipt eval_out/opencode_training_verification_calibration_20260910/RESULTS.json and doc; no task-specific scores shipped to scheduler.

## Actual four-L4 test

Private kernel `jcole75/opencode-first-candidate-l4-feasibility`, version3, scriptVersion348742808, providerRUNNING. Localrun `opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910`. Root push succeeded around09:10UTC, remote NvidiaL4/nvidiaL4, private/offline, same3datasets, Docker pin37c64f7d...; cap1800seconds public-only. Never competition-submit this diagnostic. Remaining unreserved GPU quota before push24.93318hours. Source notebook SHA f27b80a121f39bed4f09ae75170150aff2b1eedd3f531e16d125dd978b8a05f0. CPU gate10passed7.30s, old alias rejected, exact notebook source tested.

Version2 failed all23rows before inference with RoutingIdentityError despite returncode0; no valid model score. Version3 uses canonical qwen38-nvfp4 across server/workspace/routing; real synthetic evaluator workspace admission before assets/model; classifies all-worker infrastructure failures even on exit0. PRoot bridge backport retained. Full output and global-only budget preserved.

Fresh v3 browser logs at09:16:09 confirmed WORKSPACE_ADMISSION_CPU at0.2s, bridgeprobe17.5s, SERVER_STARTING217.2s; observed runtime308s. Those pass inferences derive from fail-fast code plus later-stage logs; probe JSON contents not yet downloaded. Actual four-L4 allocation observed, vLLM0.27.1/TP4/MTP2/max15seq. No inference/score at that observation. LIVE_STARTUP_OBSERVATION receipt SHA016abb48f31988ced9a41bad8256f36e71b6ed53b2042444bd41c5746ddd67b4. Dashboard now points v3 and displays observed model startup. Need fresh readiness/results observation and final artifact download around09:40UTC, then score/report/email once terminal.

Competition submission56135363 remains separate, last freshly queried PENDING with no score. No duplicate submission.

## Dashboard and remaining work

Current API identity/title verified outerAIRV. Observer now syncs and serves bounded artifact paths `scratch/airv_views/<task>/<sample_key>/scratch_<task>` as well as legacy direct scratch. Samples allowlisted, no symlinks, max32dirs/task. Both watchers restarted after this change. Focused tests27passed1warning covering scores, pending artifacts, watcher, Kaggle card and current scheduler. CPU scheduler source tests10passed; frozen-source predecessor scheduler tests8passed.

Agent recovery_bundle found33 broader historical dashboard test failures caused by tests expecting the old synchronous local_research_snapshot contract; actual background builder/cache and dashboard refresh include historical jobs. It is updating only historical projection tests to deterministic builder and retaining async API coverage. No production regression established.

Agent recovery_live_audit is investigating exact installed vLLM text-only startup support, read-only. Current GH text-only server still profiles2images with32768 encoder-token budget. Logs: model load6.7s, engine init201.60s (compilation151.33s). Need exact supported flag/source evidence and likely saved startup/memory before any future runtime pilot. Do not alter currentpair or launch another server.

Next: verify current AIRV live protocol/no workererrors and spare-slot refill; finalize/email seed10 at09:33, check automatic seed09start. Keep L4v3 status/readiness fresh. Queue next useful runtime/solver experiment before seed09 finishes~09:50, based on audits/evidence, without resuming stoppedfull120. Goal remains active and unachieved.

### 09:27 update

The full historical projection plus Kaggle-card suites pass34tests. Recovery-current renderer fixtures were stale: they omitted production's declared `rlm27EarlycodeCurrent` global, and one assertion expected old finished-count wording. Agent fixed only those tests; recovery suite13passed. No production rendering bug found. Earlier33historical/12renderer failures are resolved as test-contract issues, with job-content assertions retained. No need to rerun broad unrelated suites.

At09:27:06 current outerAIRV remains live:100%GPU,13active model requests,79043/97871MiB,KV43.90%, interval826generated tokens/s. Task workers may be in host/tool phases while model request count varies; no assertion that13requests means failed workers. Initial records metadata confirms outer_airv/max2. First sample completion and actual refill still need observation.

Active agent prepare_recovery_toolfirst is auditing whether the exact chat template consumes the medium effort parameter; recovery_live_audit is checking supported text-only startup flags and then refreshing Kaggle v3 readiness. Both read-only, no model launches. recovery_bundle completed dashboard tests. These audit findings should inform next action before queuing a successor after outerAIRVseed09.

### 09:31 audit/readiness update

Effective-effort audit resolved: exact deployed Qwen3.8 template defaults absent effort to xhigh/enable_thinking=true. Medium really changes its instruction; no token ceiling. Receipt `eval_out/opencode_medium_effective_template_audit_20260910/RECEIPT.json`, SHA63b121b6a3b55ad2fdcce8fef6b9c71744fee53cc6f3acd82aa8f3fb6d1ea852. Control interpretation remains valid, and medium branch remains retired.

Kaggle v3 actual inference observed09:27:16: runtime982.7s,public_random15,15active0waiting, fourL4 all100%,17169MiB each. No score/output artifact yet. Updated LIVE_STARTUP_OBSERVATION SHAa48fc41592be97f862f62c086efb79ea1ef71929fbedc9ad857f7e9a89d694f0; KAGGLE_STATUS/dashboard now marks actual inference/model_ready.

Installed vLLM supports `--language-model-only`, sets modality limits0 and bypasses unused encoder/cache profiling. Current text-only server still has imagecount9; profile2dummyimages,32768encodertokens. Full engine init201.6s includes151.33s compilation; do not attribute all to vision. Auditreceipt eval_out/gh200_vllm_text_only_multimodal_audit_20260910/RECEIPT.json SHA151f5d487cbb19237a6dd0790dfb79d3df2143dbfbcb302d1bc878fd63da56a2. Agent recovery_live_audit is preparing a frozen firstcandidate xhigh seed10 text-only-server pilot for after outerAIRVseed09, ONLY serverflagdelta, no dispatch. Root should validate/queue before~09:50.

Combined historical projection+recovery renderer tests44passed, only stale test-fixture/synchronous-contract edits. Kaggle card tests3passed after inference status update.
