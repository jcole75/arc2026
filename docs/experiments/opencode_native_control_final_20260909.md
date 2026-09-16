# Native-continuation control: completed 2026-09-09

The Qwen3.8-27B NVFP4 GH200 control finished naturally, with generation exit code 0 and real COMPLETED/TERMINAL markers. No tail-stop intervention occurred.

- Official top-1 and top-2: **7.5/15 (50%)**, using the full task denominator and query-averaged task credit.
- Startup-inclusive completion time: **14,881.213 seconds (248.02 minutes)**.
- Recorded token lower bound: **26,288,215** (21,682,155 prompt; 4,606,060 completion). Final HTTP/helper reconciliation is not claimed.
- Panel: the existing random15 public-evaluation research panel, with disclosed prior exposure; this is not the separate untouched confirmation panel.
- Final snapshot: `/media/jcole75/8T/arc2026-runs/opencode_native_control_final_20260909/DASHBOARD_FINAL_CONTROL_SNAPSHOT.json`.
- Authoritative remote run: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_control_random15_20260909_importfix1`.

The run satisfies the score threshold on this exploratory panel, but does not demonstrate the matched half-time target. A new baseline and separate confirmation remain required. The long tail does not justify claiming incomplete tasks were unsolvable.

The reprioritized queue advanced automatically through both short 27B screening passes and started the frozen native-continuation treatment. That treatment keeps its original model, prompt, concurrency, and reasoning limits. It remains isolated for timing. The duplicated early-hypothesis control stays skipped using its documented shared control; the user-stopped full120 remains stopped.

## Interim matched-treatment checkpoint, 2026-09-09

Using immutable checkpoint publication times, the control first reached at least 6/15 points at 2416.302 seconds (6.5 points), while native continuation first reached 6.0 points at 2408.455 seconds. Those are 40.27 versus 40.14 minutes: no material early-score speed improvement is established. The treatment is still running, so its final score and completion time remain unknown. This matched control is not the required fresh usual-original baseline.

At the diagnostic startup-inclusive 1050.266-second horizon, the latest completed-task checkpoints show 2.0 points for control and 1.0 for treatment. These values concern the completed-task policy, not an oracle choice among intermediate programs or an acknowledged-candidate policy. The checkpoint paths and hashes are saved in `/media/jcole75/8T/arc2026-runs/opencode_native_control_final_20260909/PAIRED_INTERIM_THRESHOLD_COMPARISON.json`.
