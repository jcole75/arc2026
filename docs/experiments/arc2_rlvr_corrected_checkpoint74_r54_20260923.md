# R54–R56: checkpoint74 under the corrected evaluator

**Final update, September 24 01:50 UTC:** both R56 arms finished: checkpoint74 4/50, base 9/50. The adapter was active and all outputs were attempted. The final strict comparison check rejected a date-only system-prompt change at midnight. See the [final results and contract review](arc2_rlvr_corrected_checkpoint74_r56_result_20260924.md); the dated launch/progress notes below are historical. No new training or GPU successor is running.

The [September 24 historical namespace audit](arc2_rlvr_lora_namespace_history_audit_20260924.md) subsequently confirmed the same mismatch in R29 rollout serving and R31/R32/R48/R49/R50 checkpoint comparisons. R56's verified corrected export remains unchanged and is evaluating the saved weights as a candidate; no earlier gain or loss may be attributed to checkpoint74 from those affected pairs.

## Question and control

Does preserved R29 checkpoint74 improve exact outputs per fully charged hour over a fresh unmodified Qwen3.8-27B NVFP4 base under the corrected R53 evaluator? R53 compared ThinkingCap to the base, not the RL checkpoint. Earlier checkpoint comparisons had different or defective evaluation policies, so they cannot answer this question.

The R53 loss traces do not reveal a new infrastructure failure: ThinkingCap's lost tasks included training-verified solvers that generalized incorrectly and one task that never produced a solver. The R53 native-tool and execution audits passed. Its 5/50 versus base10/50 is not grounds to promote ThinkingCap, nor evidence about checkpoint74 under the corrected policy.

R54–R56 are evaluation only. The trained arm runs first, followed automatically by a fresh base arm, with one hour per arm including startup, acceptance and cleanup. Both newly launched servers load the same read-only checkpoint export and enable LoRA; only requests routed to `checkpoint74` apply it. Base requests use `qwen38-nvfp4`. This controls the LoRA serving configuration within the pair and tests adapter compatibility before spending an hour on the control. R53's base score is context, not a replacement for this fresh control.

The harness, prompt, compaction, rescue policy, sampling, model precision, image, c15 rolling queue, seed2026092301 and multi-test-first holdout30 order remain fixed from R53. The panel is the existing30 public evaluation tasks/50 outputs, excluded from training and repeatedly used for development. No optimizer update occurs.

## Acceptance and provenance

Each arm requires unchanged adapter, adapter-config and optimizer hashes; server model registration; an unscored fixed-text check that the adapter changes served log probabilities; and a solver-written, training-verified canary using the exact frozen evaluator. The logit probes use no ARC labels and have no efficacy score. Captured model routes must equal the intended base or checkpoint route. All acceptance time is charged inside the arm. Gates fail closed.

- Root: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_corrected_checkpoint74_r54_20260923`.
- User service: `arc2-rlvr-corrected-checkpoint74-r54-20260923.service`.
- Work: `work/compare`, arms `trained` then `base`.
- 56-file bundle manifest SHA256: `0d6de7019455bba143a16a95128be5cfcce5dd4977afb0ab92c1b36d93748d2c`.
- The only code file changed from frozen R53 is `rlvr/run_arc2_model_comparison_20260923.py`; the evaluator SHA256 remains `a2008a57ec6681a80dd74913acd14347ab8d4b0b970166f5fff3a228ea85e7f6`.
- Adapter SHA256: `33e822f1176f26f24ffe6cfe0caa912eacba592a9394bdc4b7a2cea9fcb59127`.
- Optimizer SHA256: `1f294918ae0345738622709c659ce2eb6cb2ecfab3ad51331a460a5112f83d62`.
- 16 route, identity, policy and dashboard tests passed. The copied source contract and remote checkpoint hashes passed before dispatch; hardware acceptance is recorded separately.

Inspect `PREPARATION.json`, `PREFLIGHT.json`, the actual `PLAN.json`/`SERVER_COMMAND.json`, per-arm `ADAPTER_EFFECT.json`, `CHECKPOINT_IDENTITY.json`, `ACCEPTANCE.json`, capture routes, native-tool and execution audits, and final `RESULT.json`. Startup alone is not acceptance. The dashboard uses incremental current-run refresh and retains complete archived traces.

## Current state

R54 stopped at its adapter-effect gate at23:39 UTC, before any native ARC canary or holdout requests. Its two one-token probes returned identical first-token top-log probabilities for both routes. Server registration and checkpoint hashes passed, but those observations alone did not establish adapter activation. Its evidence and `AUDIT_INVALIDATED.json` are preserved; it has no efficacy score.

R55 was the next attempt at `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_corrected_checkpoint74_r55_20260923`, service `arc2-rlvr-corrected-checkpoint74-r55-20260923.service`, manifest SHA256 `c8725275bf4f2cb8cf269dced6edfb0d21ebb1a509b6100d72e40fbf70a3d216`. Only the controller changes from R54: the activation test inspects up to64 generated positions, compares logits only while the preceding generated contexts match, and adds a repeated-base control that must remain stable. It still requires positive evidence of adapter effect before the native canary or holdout.17 focused tests passed. All efficacy settings remain unchanged.

R55 also failed before any ARC request: all94 compared positions had identical base/adapted top-log probabilities, while repeated-base controls were stable. Inspection of the pinned vLLM source identified a namespace mismatch. The training export uses `base_model.model.model.layers.*`; the conditional model's HF mapper only maps `model.language_model.*` into `language_model.model.*`. The LoRA loader checks target suffixes, registers the adapter, then resets layers for which full names do not match. Successful registration was insufficient evidence of activation.

R56 serves a separate namespace export under `/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_corrected_checkpoint74_r56_20260923/serving_adapter`. All992 source tensors were verified bitwise equal after renaming; dtype, shape and configuration are unchanged, and the original checkpoint/optimizer are preserved. Export SHA256: `45e3e730c22122732c98a91498f55e6a2e350f46aa81207039d3bc11d38d6da9`. `scripts/export_arc2_lora_serving_namespace.py` codifies the export procedure. The controller pins the export checksum and requires its one-to-one namespace/value receipt, positive served effect, and the native solver gate before holdout admission.

R56 service: `arc2-rlvr-corrected-checkpoint74-r56-20260923.service`; bundle manifest SHA256: `6fd365902c6f39e3222f0e7a19c02a1db78ce2fee746a59255b0f92f1c83aae8`. The only frozen code change remains the comparison controller; evaluator and inference policy are unchanged.18 focused tests passed. Do not score or restart R54/R55. Prior adapter evaluations and rollout-serving identity need a separate audit before further RL; R53's plain-model comparison is unaffected by this adapter namespace defect.

At23:53 UTC, R56 passed the live adapter-effect gate. Maximum shared-context top-logprob differences were1.249713 and1.374991; the second probe's greedy trajectory diverged at position32. Repeated-base controls were exactly stable. Its native training-task solver gate then passed1/1 with a written, training-verified solver over three completed requests routed to `checkpoint74`. It admitted holdout evaluation automatically. `EXPORT_BYTE_AUDIT.json` separately confirms all992 tensor byte arrays are identical to the originals. These are activation and harness acceptance results, not an efficacy gain; the paired score is pending.

At23:55 UTC, `LAUNCH_VERIFIED.json` recorded67 holdout request files and GPU100% at76,261MiB/482W. The completed-capture audit found51 requests and93 native tool calls, valid capture and only the `checkpoint74` model route. R56 is performing the trained-arm evaluation; the fresh base arm follows automatically. The watcher now tracks R56 and requires historical serving/rollout activation review before further RL. Dashboard verification is separate from these remote acceptance receipts.

The local dashboard was verified with a9.2-second-old snapshot: R56 trained running, base queued, GPU100%, R54/R55 stopped and excluded from scores, and923 archived task details retained. No final R56 score is available yet.


## September 24, 01:20 UTC: trained arm finished, repeat base control running

The correctly activated checkpoint74 finished with **4/50 exact outputs** (top1 and top2), in 3,576.98 fully charged seconds (4.03 correct outputs/hour). All 50 outputs were attempted and returned; 22 had a written solver and 17 passed training verification. There were zero evaluator errors or deadline skips. Both native acceptance and adapter-effect checks passed. The source is `work/compare/trained/SCORE.json` and its `eval/EXECUTION_INTEGRITY.json` under R56.

The fresh **repeat base control** is still running. At 01:20 UTC it had 3 correct outputs with 11/50 returned, and the GPU was 100% occupied by its single vLLM engine. This is provisional, not a final comparison. R53 already scored the base at 10/50, but R56 repeats it with the same LoRA-enabled serving configuration used by the checkpoint arm. Do not substitute R53's base as R56's matched control.

R29's training is **invalid as the intended RL run**, and the affected earlier checkpoint evaluations are **invalid comparisons**. The optimizer did accumulate seven real updates from checkpoint67 to checkpoint74. Every R29 generation episode nevertheless used the unchanged base policy because serving ignored the adapters. R56 evaluates the resulting saved weights correctly; it does not retroactively validate that training process. Training and automatic successors remain on hold under the prompt-policy decision.


Dashboard clarity repair: the live page now groups both arms by experiment and keeps a completed arm visible while its mate runs. Recent evaluations show R56, stopped R54/R55, completed R53, stopped R52, and invalidated earlier checkpoint pairs, with local timestamps and explicit interpretation. R29 is marked invalid training; R56's base is labelled a repeat control. The headline now takes its timestamp from the current collector instead of retaining the stale archive timestamp. A cached compact summary omits the 93 MB of full task traces from automatic history-page polling while retaining those traces on disk and through the task-detail endpoint. Fifteen focused dashboard tests passed, JavaScript/Python syntax checks passed, and the rendered page was verified in the in-app browser. No remote evaluator or GPU process was restarted or changed.

The collector also retains completed-arm traces locally instead of retransferring them with every active-arm update. The first verified refresh after this change took 7.03 seconds, with all 923 archived task-detail entries retained. The browser summary payload is about 0.4 MB, served in 0.01–0.03 seconds.
