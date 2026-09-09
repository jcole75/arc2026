# 27B root with 9B RLM helpers: feasibility assessment

**Status:** read-only feasibility assessment, 2026-09-08. No service, GPU,
active bundle, or frozen bundle was changed.

The current RLM path is single-upstream. `LocalModelRelay` accepts one
`base_url`, identifies a helper by the `/v1/arc-rlm/chat/completions` path,
rewrites that path, and connects both root and helper requests to the same
`host:port` (`src/modules/opencode_arc_runner.py`, `LocalModelRelay`,
lines 1084-1115 and 1196-1232). `make_helper()` also reads one
`base_url`/`model_id` pair from `rlm_config.json` and sends that model ID in
the helper payload (`scripts/arc_rlm_support.py`, lines 65-113). The evaluator
currently writes only those two fields (`scripts/eval_opencode_precommit_reconcile_arc2.py`,
lines 3488-3497). Therefore the smallest real change is an opt-in second
helper route:

1. Add loopback-only `helper_base_url` and `helper_model_id` fields to the RLM
   config and provenance record.
2. Let `LocalModelRelay` parse and validate the optional helper endpoint, and
   choose it only for the already-distinct helper request path. Root requests
   continue to use the existing 27B endpoint. The Landlock bridge can remain
   one bridge port because routing happens behind it.
3. Make `make_helper()` use the helper model ID while preserving the existing
   two-call counter, 8,192-token cap, 90-second timeout, host budget file,
   training-only context, and query-label exclusion.

No OpenCode prompt change is required. The existing historical mixed runtime
already demonstrates the same general two-endpoint pattern: the direct code
model and pseudocode model had separate loopback ports and model IDs
(`eval_out/opencode_qwen35_9b_comparison_20260906/run_arm.sh`).

## GH200 memory constraint

The retained GH200 inventory records one GH200 with 96 GB HBM
(`docs/experiments/opencode_pro_hardware_inventory_20260904.json`). The
read-only source runtime receipt for the current cross-model queue records
separate model containers, but its reference KV settings are not co-resident:

| service | model | KV allocation | server admission |
|---|---|---:|---:|
| `qwen38-nvfp4-opencode-taskgroup-c30` | Qwen3.8-27B NVFP4 | 52 GiB | 262,144 |
| `qwen35-9b-opencode-c144` | Qwen3.5-9B BF16 | 48 GiB | 65,536 |

The two KV pools alone total 100 GiB, before model weights and runtime
overhead. These values come from
`eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908/SOURCE_RUNTIME_RECEIPT.json`,
whose operation is explicitly read-only Docker inspection. The current
cross-model queue is consequently sequential (each stage starts a fresh
container), not proof that the two reference configurations can coexist.

There is stronger historical evidence for a reduced-memory co-resident
layout. The mixed 27B-to-9B retry used an 8 GiB KV pool for 9B and a 24 GiB
pool for 27B, plus an explicit 0.60 GPU-memory-utilization startup bound for
the 27B process. The first attempt failed before ARC generation because the
27B default 0.92 reservation did not fit beside the resident 9B process. The
follow-up simultaneous smoke passed a forced 9B tool call and a 27B reasoning
completion with both servers resident; this is recorded in
`docs/experiments/arc_relaxed_pseudocode_optimization_20260906.md` and the
scripts under `eval_out/qwen35_9b_mixed_retry_20260906/`. That is a historical
runtime smoke, not an accuracy result for the current RLM bundle, so a new
label-free admission/decode smoke is still required.

The 24+8 GiB KV layout totals 32 GiB. The recorded weight indexes are about
21.81 GiB for the 27B NVFP4 weights and 17.98 GiB for the 9B BF16 weights,
so the simple weight-plus-KV accounting is about 71.8 GiB. The historical
smoke makes this layout plausible on a 96 GB GH200, but actual startup
headroom, compiler allocations, and concurrency must be measured before ARC
generation. The current 52+48 GiB settings must not be reused for a
co-resident run.

Swapping servers between helper calls is not a valid substitute. The root
OpenCode request waits synchronously for the helper response while retaining
its session and REPL state; stopping the 27B server to load 9B would break or
change that protocol. A genuine 27B-root/9B-helper arm therefore needs two
live endpoints, with conservative KV allocations, or a single runtime that
supports both models. The latter is not present in the current harness.

## Matched comparison

For a practical system comparison, freeze two training-only arms on the same
panel, seed, concurrency, root prompt, context/output limits, helper caps,
and host-only verifier:

- reference: 27B root and current same-endpoint 27B helpers;
- treatment: unchanged 27B root and helper requests routed to the co-resident
  9B endpoint.

Report root/helper request counts, helper first-byte and completion times,
root tokens, task completion wall time, training-pass rate, official-equivalent
host score, and solves/hour. This is a practical system comparison: the
treatment changes both helper model identity and server resource partition.

For a cleaner one-factor attribution, run a second pair with both arms using
the same dual-server resource envelope (for example root KV 24 GiB and
helper KV 8 GiB, same max sequences and admission), changing only the helper
model/weights between 27B and 9B. Require a fresh two-27B co-resident
admission smoke before treating that pair as valid. Do not mix candidates or
feed host scores/labels back into either arm.


## Implementation follow-up

An opt-in helper route is implemented in the workspace harness. The host relay, rather than the agent's model field, selects the second endpoint and enforces its model identity. Root requests continue to use their original endpoint. The helper client retains the existing relay URL, two-call allowance, 8192-token cap, reasoning policy, and 90-second deadline; its journal records the configured helper model. The evaluator and fallback launcher bind the optional endpoint/model pair into protected configuration and resume identity.

This is preparation for a future matched experiment. No current or queued frozen bundle receives the change, no second model server has been started, and no accuracy or speed result is claimed. The reduced-memory two-server setup still requires a fresh admission/decode smoke. The combined helper, configuration/resume, REPL, source-capture, and Landlock-bridge suite passed 121 tests in 30.60 seconds. An evaluator scope error found during integration was corrected before this combined validation. Final implementation hashes and validation results are recorded in `eval_out/opencode_rlm_mixed_helper_implementation_20260908/IMPLEMENTATION.json`. All four active/queued local bundles passed their original SHA256SUMS checks (17, 19, 21, and 33 files).


## Native route verification and queued GPU smoke (2026-09-08 11:36 UTC)

A real local OpenCode process completed the synthetic root -> persistent REPL -> helper -> root route in 7.76 seconds. Two scripted HTTP endpoints confirmed root model selection, host-enforced helper model selection, returned helper text in the root continuation, one consumed host helper call, and blocked direct sandbox access to either endpoint. All eleven receipt checks passed; configuration files were restored byte for byte. This used no Qwen weights and proves integration only. Receipt: `eval_out/opencode_rlm_mixed_helper_implementation_20260908/RECEIPT.json`.

The fresh GPU admission smoke is now frozen and dispatched as `opencode_rlm_mixed_helper_gpu_smoke_20260908`, controller PID 3862987. Its live state was independently checked as `waiting_for_predecessor`. It waits for the existing pseudocode/crossmodel queue to complete successfully, then for an empty GPU; it does not interrupt reference runs. The root gets 24 GiB KV, the helper 8 GiB. Actual 52 GiB root-cache metrics imply about 689k tokens at 24 GiB under a linear estimate, but this is not measured capacity and does not establish fifteen full-context slots.

The test launches both owned model servers, sends concurrent synthetic requests with a root prompt of at least 40k provider-counted tokens, and checks natural completion. Decode has no wall timeout; individual startup health observations are bounded and retried while the container remains live. Synthetic requests disable thinking only to test admission and decoding, not ARC reasoning. Cleanup targets only containers carrying this run's ownership labels. The dashboard labels this runtime preflight and exposes no ARC score.

Remote read-only validation matched both source images, mounts, derived arguments, and every bundle file. Plan SHA256: `7a6c8823c3a916b002edb02844137002bba09748ffeeb1ef4102526b82bcf463`; manifest SHA256: `a9727148dad140508882cc64919b2d0cb93b8406f07466abfe85755be508e1d5`. Combined controller, crossmodel, adapter and dashboard checks: 91 passed. No GPU outcome or solver-performance improvement is claimed yet.
