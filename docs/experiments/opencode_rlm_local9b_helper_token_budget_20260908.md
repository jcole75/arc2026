# Local 9B helper output-cap comparison (2026-09-08)

This is a frozen, training-only matched helper-delivery smoke, launched after validating the server context and runtime hashes. No query inputs or query labels are supplied. The prior corrected six-call delivery result remains immutable at `/media/jcole75/8T/arc2026-runs/opencode_local9b_helper_delivery_20260908/corrected/`.

The new run root is `/media/jcole75/8T/arc2026-runs/opencode_local9b_helper_token_budget_20260908/`. Its `PLAN.json` binds the same three training-only tasks (`332efdb3`, `d4c90558`, `18286ef8`), the same seed base `8192`, the same cell prompt, and two sequential waves with one helper call per task:

- `cap8192`: no helper-specific wall deadline, `max_tokens=8192`.
- `cap32768`: no helper-specific wall deadline, `max_tokens=32768`.

Both waves use driver concurrency 3 and the same Qwen3.5-9B Q4_K_M server. The server was prepared with four parallel slots and `n_ctx=49152` per slot; this is the admission requirement for the 32,768-token request plus prompt headroom. `SERVER_PLAN.json` and `SERVER_READY.json` are retained beside the plan.

The working harness now carries `helper_max_tokens` from the fallback CLI/resume identity into `rlm_config.json`, and `arc_rlm_support.py` places it in the helper request and journal. Missing values preserve the historical 8192 default; values above 32768 are rejected. The request seed is also journaled as `base_seed + zero_based_call_count + 1`, making the child-side outbound seed auditable. The relay can still apply an explicit `ARC_OPENCODE_SAMPLING_SEED` policy, so a real launch must inspect relay-side captured payloads before treating the seed as server-received.

The preparation is training-only and contains no query inputs or labels. The REPL has a 24,000-character cell-output bound; helper journals retain streamed responses, and the cell prints the returned `content` before `reasoning`. This diagnostic measures delivery, finish behavior, usage, and timing. It does not claim a solver score or ARC generalization improvement.

Focused validation: `126 passed` for helper support/config/integration tests and `95 passed` for the evaluator/fallback suites. The preparation command was:

```bash
python3 scripts/smoke_rlm_local9b_helper_delivery_20260908.py \
  --output-root /media/jcole75/8T/arc2026-runs/opencode_local9b_helper_token_budget_20260908 \
  --matched-token-budgets --prepare-only
```

## Completed result

The six-call run completed successfully. Root verified every helper journal hash, identical question/context per task across waves, and delivery of the complete final-content string through the actual sandboxed REPL return for all five answered calls. Both the test unit and its owned model service are inactive; all child REPL PIDs have exited and no CUDA compute process remains.

| Cap | Final answers delivered | Wave wall time | Generated tokens |
|---|---:|---:|---:|
| cap8192 | 2/3 | 139.5s | 22,229 |
| cap32768 | 3/3 | 221.7s | 27,777 |

The previously truncated task, `18286ef8`, produced a normal final answer with 16,611 generated tokens in 216.5 seconds in the larger-cap wave. Its final answer was fully returned through the REPL despite the 24,000-character stdout guard. This demonstrates that the token cap can prevent final-answer delivery; it does not establish that the resulting rule solves an ARC query. The separate training-only quality audit evaluates the hypotheses.

Root dispatched through `arc-local9b-helper-token-budget-test-20260908.service` (PID 897071), with automatic shutdown of its owned model service through `ExecStopPost`. The process explicitly unset `ARC_OPENCODE_SAMPLING_SEED`; each helper journal recorded request seed 8193. The dispatch receipt binds the source and plan hashes.

The control wave reports zero cached prompt tokens; the larger-budget wave reused cached prompts. Same seeds do not guarantee identical trajectories under different continuous batches and cache paths. Wall-time differences therefore remain diagnostic, not an isolated speed estimate for the cap. Both waves used the same expanded context configuration. No public-evaluation promotion follows from this diagnostic. A remaining integration check is whether the native OpenCode Bash tool can wait for a helper that takes longer than 120 seconds; this smoke directly exercised the REPL and relay, not a model-driven native Bash call.

Authoritative evidence: `RESULT.json`, `ROOT_VERIFIED_RESULT.json`, and `PAIRED_DELIVERY_VERIFICATION.json` in the run archive.
