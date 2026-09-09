# All-9B RLM L4 pilot with early predictions

This pilot is prepared under `eval_out/opencode_rlm_qwen35_9b_training15_l4_20260908/`.
Preparation and passing plumbing tests do not establish that inference has started.
The frozen deployment receipt and live process state are authoritative for launch.

The panel is the existing 15-task public-training implementation panel, challenge
SHA256 `8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0`.
It is shared with the queued 27B vision and summary experiments. It is not a
held-out public-evaluation panel and cannot satisfy the goal's score requirement.

The intended model is base Qwen3.5-9B BF16 on two Vast L4 GPUs, with 15 concurrent
tasks, native thinking, context 65536 and output 32768. Root task and run wall-clock
deadlines are disabled. The reference helper allowance remains two depth-one
calls, 8192 output tokens and 90 seconds per call; empty and truncated helper
deliveries must be reported separately. The 27B reference is Qwen3.8 NVFP4, so
this is a deployed-configuration comparison, not an isolated model-size effect.

## Execution and timing

The L4 owner starts and verifies the model server. The frozen pilot controller
never starts, stops or reconfigures it. It binds the observed server startup and
readiness timestamps, starts an HTTP recorder and independent candidate consumer,
waits for an initial durable empty prediction checkpoint, then dispatches the
generator. Startup, setup/preflight and generation time remain distinguishable.

An explicit Landlock RLM bridge preserves the existing host relay's seed,
helper-budget, summary and visual-context routing on hosts without usable network
namespaces. It requires ABI 4 TCP rules; only the bridge port is granted to the
agent. Protected configuration changes are audited before exact restoration.
The default isolated path and the frozen GH200 reference bundles are unchanged.
Native OpenCode and the actual REPL passed the four-L4 model-free canary recorded
in `eval_out/opencode_l4_rlm_landlock_native_canary_20260908/RECEIPT_V2.json`.
The first receipt had a stale script hash; the superseding receipt preserves the
actual executed script and leaves the original receipt intact.
The original helper portion of that canary was subsequently found to be a false
positive: it ran after the temporary helper URL had been restored and checked only
the REPL's outer error, allowing a failed helper's empty response to pass. Native
OpenCode routing and policy-denial checks remain valid within their stated scope.
The corrected canary keeps the helper under a live bridge configuration and
requires the exact upstream answer, terminal stop, a host budget increment, and
both upstream requests with the configured seed. Three negative regression cases
reject empty, failed, or unbudgeted helper results. Only the corrected target-host
receipt may establish the helper launch gate. Historical receipts are retained.

The actual 9B native marker-write smoke and final numeric Landlock worker check
have passed separately. The frozen pilot plan binds the final launch receipts.

The source queue captures stable solver revisions without executing query inputs
or returning any host result to the agent. A separate worker recomputes training
fit and executes candidate query grids under Landlock without network ports.
The selector uses training fit and deterministic provenance ordering, with at most
two distinct whole-task prediction sets. The workstation scorer alone receives
query solutions. Immutable checkpoints measure when answers actually became
available, rather than backdating them to source creation.

## Candidate rejection versus run failure

The first real Landlock consumer smoke exposed an accounting defect: a seeded
stub was correctly rejected, but that expected rejection made the consumer exit
with failure even though another candidate was published successfully. New worker
receipts explicitly classify expected candidate rejection, infrastructure error,
integrity error, and unknown error. Only an explicit candidate rejection is a
nonfatal completed queue item. Legacy and unknown failures remain fatal.

Consumer health includes durable failure and invalid-queue records across idle
scans and restarts. Restarting a consumer therefore cannot silently turn a
previous infrastructure or integrity failure into a successful run. Existing
receipts are preserved rather than relabeled.

Promotion requires a clean matched L4 original OpenCode baseline and paired public
evaluation, followed by confirmation on the reserved second random15. The earlier
four-L4 shell-read diagnostic, with mostly timed-out unchanged stubs, is not such a
baseline. Its uncapped native-read diagnostic is being investigated independently.

## Dispatched

The 31-file bundle was frozen with SHA256SUMS hash
`71d65a79bf2d34d067df62232b6b670ff9e01d8350b993663f74d0621afbfde7`
and launched on Vast instance 50208893. Controller 29347 owns capture proxy 29349,
consumer 29350 and generator 29351; the existing 9B server is 26505. Live process
inspection confirmed all five processes and 100% utilization on both L4s.
All 15 task processes were subsequently confirmed live by the L4 scheduler.

The observed server startup took 292 seconds. Initial engineering preflight and
setup took a further 1382.58 seconds before generation dispatch. This overhead is
retained in startup-inclusive checkpoint time, with its component reported
separately; this initial pilot must not be described as a clean throughput or
half-baseline-time result. The first checkpoint contained zero available answers.
Host scoring and any later prediction checks use the full 15-task denominator.

The first two completed tasks were `332efdb3` (183.59 solver seconds) and
`4258a5f9` (275.65 solver seconds). The corresponding immutable checkpoint had
two available queries and 2.0/15 official-equivalent top-1 and top-2 points on
this training panel. Its startup-inclusive publication time was 1946.07 seconds,
including the initial engineering setup described above. The other 13 tasks
were pending at this observation. These are interim training-panel results,
not confirmation of public-evaluation accuracy or the matched runtime target.

## Context-limited stop and 131072 preflight

The first dispatched pilot is preserved as a stopped infrastructure diagnostic.
Its explicit `CONTEXT_LIMITED_STOP_RECEIPT.json` records controller 29347 being
stopped after the old 65536-token admission rejected long compaction prompts;
12 task records were durable, 6 had training passes, and 3 were incomplete. The
receipt is now copied into the 8T archive beside the original synced records.
The dashboard registry marks this old run `historical_only` and disables its
live sync, so a stale `CONTROLLER_STATUS.json` cannot appear as an active 9B run.

A replacement Qwen3.5-9B TP2 server was later observed on the same host with
`max_model_len=131072`, 15 sequence slots, and server PID 42762. This is only a
server preflight: no distinct evaluator root, dispatch receipt, controller,
consumer, or run ID exists yet. It is therefore not registered or scored, and
is not combined with the old context-limited diagnostic.

## Repaired 131072-context dispatch

The repaired run `opencode_rlm_qwen35_9b_training15_l4_context131072_20260908`
was later dispatched only after a direct PID and receipt check. On Vast instance
50208893, controller 44873 owns proxy 44875, early-answer consumer 44876, and
generation 44877. The remote `DISPATCH.json` records dispatch UNIX time
1788855605.195095, server PID 42762, server readiness 1788854714, and a
131072-token model-server command. At the first local sync, the controller
heartbeat was fresh (`status=running`, no exit codes, age 2 seconds), so the
run is a live 15-way training panel rather than a prepared plan.

The dashboard registry now keeps this run as the current enabled entry while
retaining the context-limited run as a disabled historical diagnostic. Its
explicit archive and sync paths are separate. The managed summary observer
refreshes each enabled registry entry in turn, and `/api/opencode-early-submission-runs`
projects them without sharing state. The initial repaired checkpoint had no
selected answers; a subsequent live sync showed 2/15 task records and 2/15
selected query answers, with host-only interim top-1/top-2 2.0/15 and a
lower-bound 96,123 reported tokens (92,673 prompt plus 3,450 completion).
These values are interim training-panel measurements; they are not public-eval
results and the final run outcome remains pending.

The separate 4xL4 uncapped original-code plan remains unregistered until its
owner provides a matching remote dispatch receipt, controller PID probe, and
fresh heartbeat. A frozen plan alone cannot activate a dashboard sync.
