# Matched public evaluation preparation

Status: **queued on GH200** after remote manifest and prompt-only input verification (2026-09-08 14:07 UTC). Existing GH200 and local3090 experiments continue unchanged. This preparation does not establish the research goal's score or speed gate.

## Comparison

Two existing fixed panels are preserved without redrawing: random15 (23 queries) and confirmation15 (24 queries). Both use generation seed 20260910. The confirmation panel has zero known training/collection task-ID overlap; the random panel has six. Both have prior evaluation history, and base-model pretraining overlap is unknown. Query answers are absent from the transferable bundles.

The original arm retains the established structured executable OpenCode policy, including its 1,200-second solver stage, unchanged-step limit 6, and 600-second/8-step no-write rescue. These are explicit baseline-policy limits, not an uncapped accuracy ceiling. The RLM arm is the default text reference with unrestricted outer task/run duration. Both use concurrency15, native context65,536/output32,768, and the same pinned 27B NVFP4 serving configuration.

Original then RLM is the order on random15; confirmation15 reverses it. Each arm restarts the server and charges startup plus identical synthetic preflight. Filesystem and compilation caches can remain warm, so this is not a replicated cold-host benchmark. The arms must run sequentially for interpretable independent completion times; shared scheduling is measured separately by the ongoing training experiment.

The historical usual reference is **6/15 in 2,776.884 seconds at concurrency4**. It completed its outer run, but several internal stages were capped. The separate **3/15 in 1,245.18 seconds at concurrency15** is a capped speed candidate. Neither replaces the new same-panel comparison. The target is at least6/15 official top2 points within half the new matched original completion time. A 1,388.45-second historical snapshot is diagnostic only.

## Artifacts and verification

- Builder: `scripts/prepare_rlm_matched_public_pair.py`; policy commands: `scripts/opencode_matched_eval_policy.py`.
- Bundles: `eval_out/opencode_rlm_matched_public_pairs_20260908/{random15,confirmation15}/bundle`.
- Random15 manifest: `48d56e7252d5176c0d07e21da779c521405bab5beeb130cfdd08539e7d146261`.
- Confirmation15 manifest: `e6f9f0f85e96d081dac513e829527ef60bcf79deecb39665801aed6ad6d1ab72`.
- All files passed SHA256 verification, and all four command lines parsed through their actual frozen harness. See `FROZEN_ARGPARSE_VALIDATION.json`.
- 36 policy, lifecycle and scoring tests passed. Refactoring the sequential runner preserved the archived text/image commands byte-for-byte as argv lists.
- The only worktree policy change after bundle preparation removed an unused `Sequence` import; the frozen executable commands remain unchanged.

The host observer now accepts original/RLM arms, saves immutable score checkpoints, and uses the generator checkpoint timestamp rather than the observer's polling time. A canonical submission hash must match its record metadata before scoring; a transient output-first file sync cannot produce a score or falsely finalize the observer. Missing queries count as zero, and multi-query tasks use the official task-macro weighting.

Host control inputs and future score artifacts live beside `bundle/`, not inside it. Transfer **only** `bundle/` to generation. The observer and query-solution file stay on the host. Preparation itself starts no process. Subsequent dispatch created random15 controller PID4023050 and confirmation15 controller PID4023059, each verified live with a QUEUED marker. Random15 waits for the existing all9B experiment; confirmation15 waits for random15. Both also require an empty-GPU observation before starting a server. No GPU inference has begun for these comparisons at dispatch.


## Dispatch and scoring observers

Canonical dispatch receipts are beside each local bundle, with remote PID, manifest hash and command. Only `bundle/` was transferred. Read-only host services `arc-rlm-matched-random15-observer-20260908.service` and `arc-rlm-matched-confirmation15-observer-20260908.service` synchronize artifacts and score locally. Their first snapshots correctly report queued, 0 completed, and no inference. They do not send notifications or control GPU lifecycle. Public observers wait for the root terminal marker before final archival, rather than exiting as soon as the last arm freezes its generation files.


## Public-evaluation priority update (2026-09-08)

Following training-panel saturation, the three waiting controllers for full cross-model training15, its dependent mixed-model runtime smoke, and all9B training15 were retired before inference. All STARTED markers were absent and no child processes existed after binding/stopping their exact controller handles. Active summary/local9B experiments were preserved. The mixed-model smoke remains a prerequisite to revisit before a mixed-model public test; it was deferred with its old training dependency chain, not declared unnecessary.

Random15 now waits directly for the active summary pair. Its replacement waiting PID is4039838; confirmation15 remains PID4023059 and still follows random15. The replacement runtime bundle is `random15/bundle_public_priority`, manifest `0b211a9f43252432964d54082daa10fc2c3bd8062687ba13afc21714e4714049`. Only PLAN.json and COMMANDS.json changed (predecessor metadata and bundle paths); solver settings, prompts, panel and seed did not change. Previous dispatch and PLAN receipts are preserved. Authoritative queue change: `eval_out/opencode_public_eval_priority_20260908/QUEUE_CHANGE_RECEIPT.json`.

Future method comparisons use the fixed public-eval panel, with confirmation on the separate panel. Training tasks are limited to small runtime/tool-admission checks, not accuracy promotion or broad ranking.


## All9B public follow-up (2026-09-08 14:51 UTC)

The corrected all9B random15 bundle passed local frozen-parser/input checks and remote manifest, source-image, source-command and mount checks. Controller4060068 is queued behind matched confirmation15; no9B inference has started. The original invalid draft is preserved under its preflight failure receipt. Runtime bundle is `eval_out/opencode_rlm_all9b_random15_20260908_corrected/bundle`, manifest17aa920af6c87d8998c18a33d777a5bd4c3ec79b56ccbad3257b24d1c13f5a29. Dispatch, current PLAN/challenges and host scoring live under `eval_out/opencode_rlm_all9b_random15_20260908`. The read-only managed observer scores official task-macro top1/top2 with23 queries across15 tasks and retains coherent prediction-checkpoint scores. Training-collection overlap6/15 and prior benchmark exposure are disclosed; no task answers enter the solver bundle.

The matched random15 original arm has started onGH200 with15 tasks/c15. The full120 remains intentionally stopped at117completed; no restart was scheduled. No additional Vast spend was initiated.
