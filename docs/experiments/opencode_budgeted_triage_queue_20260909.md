# Budgeted development validation queue — 2026-09-09

## First measured result and automatic handoff, 20:01 UTC

Seed 20260909 reached its declared budget and retained **3.0/15 official top-1 and top-2 points (20%)** in the completed-task dashboard score, with 5 naturally completed tasks and 10 budget-censored tasks. All 15 tasks remain in the denominator. Exact per-admission horizon and acknowledged-candidate analyses are separate host-only outputs; this final dashboard score must not substitute for those timestamp-bound policies.

The final `text/CLOCK.json` records **1370.4523 startup-inclusive seconds (22.84 minutes)** and generation exit 143. `BUDGET_CENSORED.json` binds the planned cutoff at 1788984088.051285 to the actual SIGTERM at 1788984088.0933542. `BUDGET_RESULT.json` classifies the run as `budget_censored`, with all 15 admission hashes and no fabricated COMPLETED marker. Startup and draining are additional to the 1050.2663-second per-task scoring horizon; this run is not a demonstration of the startup-inclusive half-time goal.

The queue advanced automatically to seed 20260910 at 1788984091.1771564; its STARTED marker is 1788984091.9815736, with verified live supervisor 1228576 and pair controller 1228577. The first controller and owned generation process exited. Historical deployment details below describe their states at the earlier dispatch time.

The two ordinary-RLM development measurements are now queued immediately after the active native-continuation treatment on the GH200. This replaces their old uncapped queue entries. The active treatment is unchanged and remains isolated for its matched timing comparison.

## Actual deployment

- Remote queue controller: PID 1027914; first frozen pair controller: PID 1027959, waiting for the native treatment.
- Queue receipt: `/media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_queue_20260909/QUEUE_DISPATCH.json`.
- Runs: `opencode_task_triage_budgeted15_seed20260909_20260909` then `opencode_task_triage_budgeted15_seed20260910_20260909`.
- The next early-hypothesis controller, PID 854396, was verified childless and not started, then parked with SIGSTOP. The queue resumes that exact process afterward using its saved argv and process start identity.
- Old uncapped development controllers 801088 and 801270 were retired before inference; their plans and retirement receipts remain intact. Their six obsolete local observers were stopped; six new capture/score/remote-clock observers are live.
- Both new bundles were copied to the GH200 and verified with their complete SHA256SUMS. All 29 solver/source/prompt/model/panel/telemetry files are byte-identical to CLOCKFIX2; only plan/command metadata and manifests changed.

This is an actual queued deployment, not a solver result. At deployment, neither budgeted solver had started model inference.

### Later scheduling revision: baseline before teacher/coders

At 18:47 UTC, the unstarted original-policy waiter was replaced with a scheduling-only revision. The current order is native treatment → budgeted seed 20260909 → budgeted seed 20260910 → early-hypothesis → fresh original baseline → single-call teacher/coders. Solver settings and the active native comparison were unchanged.

The revised original controller is PID 1179860, owned by ubuntu, waiting on early-hypothesis completion. Its PLAN hash is `5142174603ccc2d2e90593f43a945f28f4a20301de3e52a337540a01da4b8b73`. The original waiter 982835 was retired before inference. The unchanged single-call controller 710016 is parked; watcher 1179900 resumes that exact process after the revised original publishes real TERMINAL and COMPLETED markers. Both new handles and the parked state were verified remotely, and the dashboard reports the revised predecessor with valid hash bindings.

Old bundles and receipts were preserved. The revision and transition evidence are under `/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_schedule_revision_early`. Root validation passed 16 focused dashboard/transition tests, then all four transition tests after correcting the SCP destination to the explicit revision directory.

## Measurement and stop policy

Use the same 15-task, 20-query public-evaluation-derived development panel and seeds 20260909/20260910 at concurrency 15. This panel has disclosed prior full120 exposure and six known collection/training exposures; it is not the independent confirmation panel. Query outputs remain host-only and never enter the screen, solver, candidate selector, or queue.

Each task's scoring horizon is 1050.2663223743439 seconds after its immutable admission timestamp. The supervisor waits until the latest admission plus that interval and a 20-second publication drain, then records signal intent durably and sends SIGTERM only to the verified fallback generation child. The frozen pair controller performs cleanup and writes its real terminal marker. Published candidates and captures are retained. The supervisor writes `BUDGET_CENSORED.json` and `BUDGET_RESULT.json`; it never manufactures `COMPLETED`.

The drain is not extra score budget: host analysis uses each task's own admission-plus-budget cutoff and eligible publication timestamps. Natural completion, budget censoring, and infrastructure failures are distinct outcomes. An unfinished task is not evidence of eventual unsolvability.

A 2400-second startup-inclusive guard stops the owned generation child if admission evidence is incomplete or delayed. If no owned generation child exists because startup itself is stuck, the supervisor reports an attention state rather than guessing which process to kill. Therefore this is not an unconditional hard timeout on model loading. Startup, screening, draining, and all helper/verification overhead must still be counted in any end-to-end comparison.

The second seed starts only after the first has a source-bound terminal result classified as natural completion or budget censoring. On infrastructure failure, the queue does not advance to that second pilot and resumes the parked ordinary queue. Empty-GPU admission remains enforced by the frozen pair runner.

## Analysis and validation

The direct-response 9B forecasts remain in shadow mode. Their two-seed agreement study found substantial probability shifts, so no routing thresholds are enabled. Once actual solver horizon evidence arrives, compare forecasts with completed-task and acknowledged-candidate policies separately, and with simple visible task features/uniform allocation. Prepared host-only commands are in `/media/jcole75/8T/arc2026-runs/opencode_triage_budgeted_remote_ack_20260909/HOST_SCORING_COMMANDS.json`.

Nine synthetic supervisor/queue lifecycle tests pass, including a real subprocess SIGTERM path with missing admission evidence, natural completion, budget censoring, and resumed parked-controller identity. Capture and remote-clock configuration validation passed for both source-bound seeds. These checks validate the machinery; the score and speed goal still requires measured outcomes, matched baseline timing, a separate confirmation panel, and actual four-L4 evidence.
