# Early executable hypothesis: interim observation

The 27B treatment started on the GH200 at 20:24:27 UTC on September 9, 2026. It uses the existing random 15-task public-evaluation research panel (23 queries), with its disclosed prior exposure. It is not the separate confirmation panel. Concurrency is 15; the frozen instruction asks for a runnable hypothesis sooner, with the existing reasoning allowance and training-only feedback.

**Update at 20:50 UTC:** six completed tasks banked **6/15 official top-1 and top-2 points (40%) at 1,514.65 startup-inclusive seconds (25.24 minutes)**. The existing RLM control first reached at least six points at 2,416.3 seconds (40.27 minutes): this treatment took about 62.7% as long to reach that threshold. This is a milestone comparison against the RLM control, not final completion time or the fresh usual-original baseline. The goal remains unproven. Nine tasks were still unfinished. Receipt: `SIX_POINT_MILESTONE.json` and its immutable source snapshot `SCORE_OBSERVATION_20260909T2050.json` under the evidence directory below.

At the host checkpoint at **1,219.40 startup-inclusive seconds**, four tasks had completed and banked **4/15 official top-1 and top-2 points (26.67%)**. Eleven tasks were unfinished. The existing control reached four points at 1,224.7 seconds, so this interim milestone does not demonstrate a useful speed advantage. Neither the final score nor the goal's matched completion-time target has been established. The fresh original-source baseline remains queued after this experiment.

At 561.67 startup-inclusive seconds, all 15 solver files were still initial stubs despite 149 observed tool calls. Inspection of representative tool actions showed task-file reads and training-grid analysis. By the later snapshot, four solver files had changed. The optional instruction therefore did not cause immediate code delivery; continue measuring actual candidate publication rather than assuming it changes behavior.

Evidence is under `/media/jcole75/8T/arc2026-runs/opencode_early_hypothesis_efficiency_20260909`: `OBSERVATION_20260909T2035.json`, `OBSERVATION_20260909T2045.json`, and `SCORE_OBSERVATION_20260909T2045.json`. Execution observations contain event metadata, not query labels. Host scores do not feed generation or selection.

The local early-candidate observer required a versioned restart after shared receipt-source changes invalidated its strict implementation binding. The last v2 scan was at 20:35:00 UTC and had zero captured sources. A fresh v3 capture and scorer launched at 20:44:03 after a successful Bubblewrap canary in the exact `chatgpt` AppArmor service context. Historical v2 receipts remain unchanged; predictions recovered by v3 receive their actual new publication times. The instrumentation gap must not be backdated or treated as proof that no candidates existed. The remote solver was not restarted or modified. The ordinary completed-task score observer recovered the durable checkpoints separately.

Capture transition evidence: `/media/jcole75/8T/arc2026-runs/opencode_early_hypothesis_host_candidates_20260909_importfix1/treatment/CAPTURE_RESTART_20260909.json`, `CANARY.executionv3.json`, and `WATCH_LAUNCH.executionv3.json`.

At the 21:07 UTC observation, completed-task scoring has reached **6.5/15 official top-1 and top-2 (43.33%)**, with seven completed tasks and eight unfinished. The score checkpoint is **1,750.2531 startup-inclusive seconds (29.17 minutes)**. This is an intermediate score checkpoint, not final completion time; all 15 tasks remain in the denominator. The snapshot is retained as `SCORE_OBSERVATION_20260909T2107.json` in the efficiency evidence directory. No frozen stopping policy was changed.

The separate capture-v3 durable-publication curve is slower than those completed-task checkpoints: 6.0/15 became durably published host-side at 1,831.84 seconds (30.53 minutes), and 6.5/15 at 2,259.42 seconds (37.66 minutes). Do not substitute the 29.17-minute completed-task checkpoint for capture publication latency. Capture v3 has zero infrastructure failures, seven source candidates and nine available queries at this observation. The earlier v2-to-v3 gap and host filesystem/collection overhead limit the early-publication comparison. Live GPU evidence at 21:05:49 UTC was 94% utilization, eight active requests, zero waiting, and 84,626 MiB allocated; the original-baseline controller was alive and waiting without a model listener. Receipt: `LIVE_AUDIT_20260909T210549Z.json`.

## Fixed-horizon comparison at 21:13 UTC

Completed-task checkpoints (full 15-task denominator) give:

| Startup-inclusive budget | RLM control top-2 points | Early-hypothesis top-2 points |
| --- | ---: | ---: |
| 15 min | 1.0 | 0.0 |
| 20 min | 3.0 | 3.0 |
| 25 min | 4.0 | 5.0 |
| 30 min | 4.0 | 6.5 |
| 40 min | 5.5 | 6.5 |
| 45 min | 6.5 | 6.5 |

This supports an advantage at the 30-minute checkpoint, not a general twofold speedup. Host capture publication is a separate clock as explained above. At the 47-minute execution snapshot, seven of 15 files were still seed stubs; these seven tasks had used 233 tool calls and about 5.01 million completed-step input/output tokens. Mentioning `tests.py` in a tool input does not establish that a real candidate was tested. The prompt addendum has not removed the delayed first-program bottleneck.

Keep the fresh original baseline next, followed by the already-frozen single-call pseudocode teacher with 27B and 9B coders. That comparison directly tests a more substantial change in how early an implementation can be obtained. Do not add further wording variants or promote confidence routing from the small shadow-screen results. Evidence: `FIXED_HORIZON_COMPARISON_20260909T2113.json` (source-file hashes retained) and `OBSERVATION_20260909T2111.json` in the efficiency directory.

## External pilot budget and next comparison

At 21:54 UTC, a one-shot supervisor was attached to the existing generation process with a 6,000-second startup-inclusive cutoff (22:04:27 UTC). This is an explicitly post-hoc, mid-run policy change, not a preregistered timeout or a natural completion-time result. The decision used visible execution evidence: four tasks still had the original empty solver after roughly 80 minutes of solver time. Existing predictions, raw records, model output and immutable candidate captures are retained. A pidfd binds the stop to the exact generation process; its existing parent retains server cleanup ownership. The original frozen solver settings and reasoning allowance were not edited.

The fresh usual-original baseline was moved to a new immutable scheduling revision that can start independently after the early pilot publishes TERMINAL and the GPU is empty. Only PLAN.json and COMMANDS.json changed; model/panel/solver source stayed byte-identical. Replacement waiter PID 1300523 supersedes the pre-inference waiter 1179860. The active 100-minute budget supervisor is PID 1300527. Policy and dispatch receipts are preserved in the efficiency evidence directory.

After the stopping decision was recorded, the host score observation at 21:56 UTC showed 11 completed tasks and 7/15 official top-1 and top-2 points (46.67%); its latest completed-task checkpoint is 4,622.15 seconds (77.04 minutes). The four unfinished tasks remain in the denominator. This score was not used by the stopping process. `SCORE_OBSERVATION_20260909T2156.json` preserves the observation.

The stop completed at 22:04:32.71 UTC, after 6,005.07 startup-inclusive seconds including cleanup. The generation process and model server stopped; no COMPLETED marker was fabricated. The exact saved submission and records hashes are identical before and after stopping. A fresh host-only score of those bound terminal files is **7/15 official top-1 and top-2 (46.67%)**, with 12 naturally returned tasks and three externally censored tasks, equivalent to 4.20 official points/hour over this full pilot budget. Evidence: `terminal100/HOST_SCORE.json`. This does not supersede the more informative earlier score-versus-time curve. The next original run began at 22:04:34.43 UTC, approximately 1.72 seconds after the budget supervisor observed terminal cleanup.

The single-call teacher queue was also replaced before inference with a new immutable schedule-only clone pointing to original-baseline completion. Controller PID 1304475 replaces the parked teacher 710016 and obsolete resume watcher 1179900. Only the predecessor fields of PLAN.json changed; all teacher/coder source, model, seed, panel and output settings remain identical. This avoids leaving the teacher blocked on the now-censored early pilot.
