# Uncapped original code-only control plan — 2026-09-08

Status: **draft only; not dispatched**. This plan is for the sole 4×L4 owner. It does not start, stop, or modify a GPU process.

The predecessor `opencode_original_random15_l4_native_tools_verified_20260908` is not a natural original-code baseline. Its receipt recorded all 15 solver stages at the 1,200-second ceiling, 14 no-write rescues at 600 seconds, and an unchanged-solver cap of six turns; 14 tasks kept the seeded stub. The resulting 1/15 score is therefore budget-censored.

This replacement keeps the same label-free fixed random15 panel (15 tasks, 23 queries), Qwen3.8-27B NVFP4 TP4 server, `qwen38-l4-tp4-context262144-v2`, generation seed `20260909`, concurrency 15, digits encoding, `xhigh`, visible-SJF ordering, PRoot v5.3 native-tool profile, 65,536-token client context, and 32,768-token output allowance.

The policy changes are explicit:

- `--no-task-timeout --deadline-seconds 0 --final-buffer-seconds 0` removes task and outer run cutoffs. The effective stage timeout becomes infinite in the current parser.
- `max_agent_steps` and `max_unmodified_solver_steps` are omitted; both parser defaults are zero, so neither watchdog is active.
- `--no-write-rescue-timeout 0`, `--disable-runtime-recovery`, and `--disable-direct-candidates` remove repair/direct-grid stages.
- `--stop-on-training-pass` remains the only early model stop, based on the immutable training verifier.
- There is no `--rlm-training-context`, training REPL, helper, or vision flag.
- `--single-code-only --code-only-phase2-prompt --structured-synthesis-prompt` preserves the v3 Phase-2 executable-code prompt and structured ARC induction layer. The remote solver must never receive test labels, predictions, or score feedback.

The generation argv is:

```text
[
  "/usr/bin/python3",
  "-u",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/scripts/run_nvarc_opencode_fallback.py",
  "--board-encoding",
  "digits",
  "--opencode-variant",
  "xhigh",
  "--context-size",
  "65536",
  "--output-limit",
  "32768",
  "--no-task-timeout",
  "--deadline-seconds",
  "0",
  "--final-buffer-seconds",
  "0",
  "--max-items",
  "0",
  "--no-write-rescue-timeout",
  "0",
  "--detailed-training-feedback",
  "--stop-on-training-pass",
  "--disable-runtime-recovery",
  "--disable-direct-candidates",
  "--airv-mode",
  "single",
  "--single-code-only",
  "--code-only-phase2-prompt",
  "--structured-synthesis-prompt",
  "--job-order",
  "visible-sjf",
  "--concurrency",
  "15",
  "--prompt-only-test-inputs",
  "--task-panel-manifest",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/PANEL_MANIFEST.json",
  "--task-panel",
  "confirm",
  "--bwrap-bin",
  "/workspace/arc-runtime/bwrap",
  "--proot-bin",
  "/workspace/arc-runtime/proot-v5.3.0-x86_64-static",
  "--proot-lib-dir",
  "/workspace/arc-runtime",
  "--sandbox-python-bin",
  "/usr/bin/python3",
  "--proot-allow-bash",
  "--proot-native-tools-verified",
  "--opencode-sandbox",
  "--sandbox-network-mode",
  "proot",
  "--challenges",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/challenges.json",
  "--nvarc-submission",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/empty_baseline.json",
  "--output",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/pilot/submission.json",
  "--records-output",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/pilot/records.json",
  "--scratch-root",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/pilot/scratch",
  "--base-url",
  "http://127.0.0.1:8043",
  "--model-id",
  "qwen38-l4-tp4-context262144-v2",
  "--opencode-bin",
  "/workspace/arc-runtime/opencode",
  "--early-source-queue",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/early_queue",
  "--early-source-run-id",
  "opencode_original_random15_l4_uncapped_codeonly_20260908",
  "--early-source-provenance",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/PLAN.json"
]
```

The model server stays on loopback port 8042. The tested incremental SSE proxy must listen on 8043 and forward to 8042:

```text
[
  "/usr/bin/python3",
  "-u",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/scripts/capture_openai_http_traffic.py",
  "--listen-host",
  "127.0.0.1",
  "--listen-port",
  "8043",
  "--upstream-host",
  "127.0.0.1",
  "--upstream-port",
  "8042",
  "--capture-root",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/http_capture"
]
```

The generation uses `--base-url http://127.0.0.1:8043`, so the bundle must contain the `read1(64 KiB)` proxy from [the SSE audit](/home/jcole75/arc2026/docs/experiments/opencode_capture_sse_read1_audit_20260908.md), whose current workspace hash is `963ce373850d143404f7a00a2f81fb34b550ab8676b8a43e095db22d3e456dcd`. The older frozen bundles use `read(64 KiB)` and must not be copied unchanged.

The early-answer queue is enabled in the generation argv. The label-safe consumer command is:

```text
[
  "/usr/bin/python3",
  "-u",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/scripts/opencode_early_answer_consumer.py",
  "--queue-root",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/early_queue",
  "--output-root",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/early_worker",
  "--solver-workspace",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/pilot/scratch",
  "--watch",
  "--terminal-marker",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/GENERATION_TERMINAL",
  "--poll-seconds",
  "1",
  "--max-workers",
  "2",
  "--max-attempts",
  "2",
  "--worker-timeout-seconds",
  "15",
  "--worker-sandbox-backend",
  "landlock",
  "--checkpoint-root",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/early_checkpoints",
  "--challenges",
  "/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908/bundle/challenges.json",
  "--run-id",
  "opencode_original_random15_l4_uncapped_codeonly_20260908",
  "--run-started-unix",
  "<server_launch_unix>"
]
```

The existing `scripts/run_rlm_l4_early_pilot.py` controller can be reused once this plan is frozen into its expected schema: `status=frozen_ready_to_dispatch`, `runtime`, and `fixed_solver_arguments` must be present, and the fresh server-clock path/hash must be bound. Its pre-generation readiness barrier is intentional and safe. `consume_once` calls `_publish_checkpoint` before queue discovery, so an initially empty queue creates one durable full-panel empty snapshot and then unblocks the controller. The synthetic receipt is [EARLY_EMPTY_QUEUE_SMOKE.json](/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_uncapped_codeonly_20260908/EARLY_EMPTY_QUEUE_SMOKE.json); it observed zero queue items, one empty checkpoint, and a clean watch drain with no model or score access.

The controller should start proxy, consumer, and generation, persist `COMMANDS.json`, `DISPATCH.json`, and `CONTROLLER_STATUS.json`, write `GENERATION_TERMINAL` only after generation exits, wait for consumer drain, and persist `FINAL_STATUS.json` and `TERMINAL`. The controller argv and its required fixed solver arguments are recorded in [PLAN.json](/home/jcole75/arc2026/eval_out/opencode_original_random15_l4_uncapped_codeonly_20260908/PLAN.json).
Before dispatch, build an immutable bundle and regenerate `SHA256SUMS`. Bind the panel hash `b053334984c414d5ff6a611b2e4fe170aae820519ef6ac6ec724b2686e01cd02`, challenge hash `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`, all runtime hashes in `PLAN.json`, the proxy readiness receipt, the v5.3 native-tool canary, fresh server launch/ready times, and the final argv hash `42131bb56ad2e296f2d55b9689b35340e6cfc2f81f22486b4cd5f61cd92e80a3`. Use a new output/scratch root and never resume or overwrite the v3 root.

This is a capability/runtime diagnostic. After completion, score all durable checkpoints host-side and report natural startup-inclusive elapsed time and official top-2 points/hour. It is not comparable to a 30-minute competition budget until a separate bounded run is made.
