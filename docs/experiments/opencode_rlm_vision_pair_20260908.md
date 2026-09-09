# RLM text/vision comparison: implementation and frozen queue

At preparation time, the uncapped random15 and full120 RLM references were preserved unchanged. They use text/numeric inputs, a Qwen3.8-27B NVFP4 root, and same-model optional helpers. This experiment adds image input to the native RLM solver; it does not reuse the earlier separate pseudocode-to-code pipeline as an RLM result.

## What changed

`--rlm-vision` renders supplied training input/output boards and query-input boards as deterministic PNGs, using the existing renderer at 32 pixels per cell. The renderer rejects query-output fields before writing any files. Images and their SHA256 manifest live in the host fixture beside the workspace, outside the Bubblewrap mounts. The isolated model relay attaches those images only to the root task message at the provider boundary. It never adds them to helper calls, even when a helper repeats the image marker. Exact training grids remain in the REPL, and exact query grids remain in the root prompt.

The existing text path is unchanged unless the flag is enabled. Image hashes, counts, paths and delivery records are retained in the audit. The HTTP capture proxy records the actual multimodal request and model responses. This uses the provider's ordinary `image_url` content parts, supported by [vLLM's multimodal interface](https://docs.vllm.ai/en/latest/examples/generate/multimodal/).

## Validation

- Existing runner/RLM tests: 53 passed, one skipped before the additional visual tests.
- Focused visual-context, RLM integration/relay and renderer selection: 13 passed.
- Actual local OpenCode 1.18.21 plus isolated Bubblewrap and a synthetic HTTP model completed a training-verified horizontal-reflection program. Both root requests contained three images; the agent workspace contained no PNGs or query data; the host produced the expected query result after the agent stopped. Protocol audit passed. This was a wiring test with **zero GPU requests**, not model accuracy evidence.
- The first synthetic identity fixture was correctly rejected by the existing copy-input candidate filter; the revised reflection fixture exercises publication without changing that filter. Both receipts/records are retained.

Passing native smoke receipt: `/media/jcole75/8T/arc2026-runs/rlm-vision-native-smoke-20260908-v2/RECEIPT.json`.

## Frozen comparison

Run: `opencode_rlm_vision_pair_training15_20260908`.

The panel is the existing salted-hash 15-task ARC-AGI-2 **public-training** canary. Its maximum image count is nine. Labels are absent from the remote challenges. Query scores are computed only by the workstation. This panel measures implementation and candidate throughput; it cannot establish the public-evaluation goal.

Both arms use Qwen3.8-27B NVFP4, the same vision-enabled server, MTP2, a 40 GiB KV allocation, 65,536 model context, 32,768 root output limit, concurrency 15 and seed 20260909. The server image is pinned by the source container's immutable Docker image ID at startup and its command/mount identities are recorded. The only treatment is supplying board images plus their identifying caption to the root. Helpers stay text-only and retain their existing limits. No root-task or outer-run wall-clock cutoff is added. Both arms perform the same synthetic image-admission preflight, included in their startup clocks, before ARC generation.

The order is text, then images. Report startup and generation separately; cache/startup order effects remain a limitation. These paired server settings differ from the earlier text-only uncapped reference, so compare the new arms to each other for the modality effect. A later repeated or reversed-order comparison is necessary before treating a one-seed timing advantage as established.

## Dispatch evidence

The detached runner was dispatched to GH200 with PID **3447360** at Unix time **1788835516.2918358**. Its live process and `QUEUED` receipt were verified. It waits for `opencode_rlm_public_eval120_uncapped_20260907` to reach terminal with generation exit code zero, then requires an empty GPU process inventory before starting. It neither stops nor changes the predecessor. A failed predecessor or unexpected GPU owner blocks the new pair for inspection.

Frozen bundle SHA256 manifest: `608d3b192dc413e6ced2835102e403c71bab783ae244e68b00c7327e9848a213`.

Local plan/dispatch: `eval_out/opencode_rlm_vision_pair_training15_20260908/`.
Remote bundle and run: `/lambda/nfs/east-3/arc2026-drm/{bundles,runs}/opencode_rlm_vision_pair_training15_20260908`.

**At dispatch: queued, no inference result.** Hardware vision readiness must pass the synthetic image request before each arm generates ARC candidates. No accuracy or speed improvement is claimed from the implementation tests.

## Startup amendment before inference

At 2026-09-08 03:00 UTC, the queued wrapper was amended to remove its automatic 600-second model-startup cutoff. The L4 investigation had shown that compilation can still be progressing beyond an observation window. The new wrapper polls health and container state, records `STARTUP_STATUS.json`, and fails when the container is authoritatively exited/dead; transient health or Docker-inspection timeouts leave the live process running. ARC generation settings, panel, order and seeds are unchanged.

Two regression tests passed: a live server becomes ready after 1,200 simulated seconds despite an inspection timeout, and an exited server fails immediately. Only the waiting wrapper PID 3447360 was stopped, after checking that inference had not started and the full120 predecessor remained active. The replacement queued wrapper is PID **3454884**, verified live at dispatch. The full120 process and GPU server were untouched.

Amended bundle manifest SHA256: `6dd739b334de23184fe0a5d4c8aafae186dcbc24866ece8217dcf51cece70d21`. The original script, plan, manifest and dispatch receipt are retained under `eval_out/opencode_rlm_vision_pair_training15_20260908/startup_guard_amendment_20260908/`, with the amendment receipt. This is a pre-inference infrastructure correction, not a restarted result.

## Image continuity amendment before inference

The completed random15 native SQLite audit found 111 automatic compactions. OpenCode can replace the original task message with a summary, so an image relay that only recognizes the initial task marker would silently stop supplying images later in the task. The relay now restores the identical, hash-verified supplied boards on the surviving root user message when that marker is absent. It preserves all original message content and tool-call ordering. Helper calls remain excluded even when their text contains a root marker or a continuation request. The audit event records `root_images_restored_after_summary`.

The visual-context, relay, native-integration and startup regression selection passed **16 tests**. The broader existing runner selection plus context-cost audit test passed **47 tests, one skipped**. The queued wrapper alone was restarted before any inference; the original module and receipt remain in `vision_summary_amendment_20260908/` beside the preceding amendment. The current queued PID is **3457682** and current bundle manifest SHA256 is **`92d166960bc1560ada0f58f9a451c2362a14821c5a9401b3fbd7d8db998a19a9`**. The frozen current full120 reference was not changed.

## First-image admission amendment before inference

The queued synthetic image-admission request also had a 120-second socket timeout. Because the first real image request can compile after server health becomes ready, that timeout could invoke the wrapper cleanup and stop a still-working server. It now has no request wall deadline. Transport errors still surface, and the probe remains a 256-output-token synthetic input check, never an ARC reasoning ceiling. The startup/image-admission regression selection passed three tests.

Only waiting wrapper PID 3457682 was stopped, after verifying the full120 predecessor was nonterminal and the vision pair had not started inference. Replacement PID **3478139** was verified live. Current manifest SHA256: **`9f998172f27febd5cd33cc8b684f814624d27264903de467209d3cee657e1766`**. Original code, manifest and dispatch plus amendment metadata are retained under `eval_out/opencode_rlm_vision_pair_training15_20260908/image_preflight_amendment_20260908/`. The current full120 run and all ARC generation settings are unchanged.

## Server admission correction before inference

The frozen random15 native audit found summary inputs up to56,647tokens and solver inputs up to47,858tokens. Exact native HTTP captures still request32,000outputtokens despite the configured32,768allowance. A server admission limit of65,536 could therefore reject requests produced by the frozen native context policy. This is distinct from the solver working-context setting.

Both queued comparison servers now retain the original reference server admission limit **262,144**, while the native solver working context remains **65,536**, configured root output **32,768**, and all prompts, seeds, concurrency, KV allocation and arm policies stay unchanged. Only waiting wrappers were replaced after confirming neither pair had begun inference and the full120 remained live. No active GPU process was changed.

Current queue PID **3497683**; current manifest SHA256 **`8e0e9fbc2565b6a3f4a065a42d72f96fc3e48ee30c5660fe554629ae2a60e85b`**. Original runner, plan, manifest and dispatch are retained under `eval_out/opencode_rlm_vision_pair_training15_20260908/server_admission_amendment_20260908/`. This is a pre-inference admission correction, not a changed or restarted score result.

## Completed comparison, September 8

Both arms completed all15 public-training tasks with generation exit code0. Host scoring gives the following official-equivalent task-macro scores; this is not public-evaluation promotion evidence.

| Arm | Top1 / Top2 points | Startup-inclusive minutes | Start-to-ready seconds | Post-health minutes | Reported tokens (lower bound) | Points/hour including startup | Points/hour after health |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 13 / 13 of15 | 19.10 | 289.45 | 14.27 | 2,525,181 | 40.84 | 54.65 |
| images | 15 / 15 of15 | 21.52 | 106.73 | 19.74 | 3,459,960 | 41.82 | 45.59 |

Images solved the two text misses,2697da3f and39e1d7f9, with no regressions on this panel. Their recorded root/helper usage was37.0% higher and they took38.3% more time after server health. This does not establish the total-token ratio, because hidden compaction usage has not been reconciled. Startup-inclusive points/hour improved only2.4%; after removing the unequal server-start phases, points/hour was16.6% lower. The first text startup took289.45s versus106.73s for images after restarting the same container, so a blanket claim that vision improves throughput would be unsupported. Post-health time still includes synthetic preflight and proxy setup; it is not pure decoding time. Fixed arm order/cache effects and the easy training panel limit interpretation.

Vision merits public-evaluation testing for accuracy. It is not yet the efficiency winner. The next shared-server summary-policy pair tests a separate way to reduce compaction overhead without cutting root reasoning. A matched original OpenCode public-evaluation baseline and independent15 confirmation remain required.

Reproduction: scripts/report_rlm_vision_pair.py. Machine-readable receipt: eval_out/opencode_rlm_vision_pair_training15_20260908/FINAL_COMPARISON.json; it checks final task coverage, exit codes, reported-token availability and runtime protocol identity. Whole-run token completeness is not established.


Token-accounting correction (2026-09-08): the native compaction audit exposed missing usage receipts in the shared RLM pipeline. The vision totals are now conservatively labeled lower bounds pending independent capture reconciliation. Accuracy and observed timing are unchanged; the prior JSON is preserved as FINAL_COMPARISON_before_compaction_accounting_audit.json.
