# Local 9B early-analysis coder pilot — 2026-09-09

This pilot completed on the local RTX 3090 while the frozen GH200 continuation comparison ran independently. It tests whether a small coder can turn a saved early slice of the larger model's analysis into an executable draft, compared with receiving only the same training pairs. It is a training-only mechanism test, not an official ARC score or end-to-end speed result.

The task selection was the first three lexicographic tasks still containing the exact initial solver stub at the saved treatment observation: `16b78196`, `2d0172a1`, and `4c7dc4dd`. Selection did not use query correctness. The panel has prior research exposure; `4c7dc4dd` has known training/collection exposure.

The teacher context is assistant text emitted within 600 seconds of the first recorded stdout event. This timestamp is not an immutable admission timestamp, and the text is not a complete record of internal analysis. Two tasks have available notes (5,609 and 3,201 characters); `2d0172a1` has none. Its note-assisted case is explicitly unavailable. There are five model requests: three training-only controls and two note-assisted attempts, giving only two paired comparisons. No query grids or answers are supplied to this pilot.

The model is the existing Qwen3.5-9B Q4_K_M GGUF, with thinking enabled, 32,768 maximum generated tokens, two concurrent slots, and 65,536 context tokens per slot. Both conditions share sampling seed 20260910 and the same code-format/runtime requirements. There is one candidate per request and no repair. Notes are framed as fallible hypotheses; old workspace instructions inside them are not current instructions.

Generated code is checked against training pairs in the existing frozen Bubblewrap sandbox. A length-limited response remains budget-censored; if it contains a complete executable candidate, that candidate can still be checked. Missing notes, generation censoring, parser errors, execution limits, and training mismatches remain distinct. Neither training success nor failure establishes query correctness.

Root verified the model and server binary hashes, synthetic sandbox execution, parser preservation of imports/helpers, and live server context. The server became ready in 4.03 seconds after process launch with a warm filesystem cache. The controller owns server/client cleanup and a 3,600-second generation guard; startup has a separate 300-second readiness guard. These local measurements cannot establish four-L4 feasibility, and any future full-pipeline comparison must charge the teacher prefix plus coder and startup costs.

Artifacts, frozen protocol, requests, responses, and per-case receipts are under:

`/media/jcole75/8T/arc2026-runs/opencode_local9b_early_analysis_coder3_20260909`

The actual dispatch is bound by `ROOT_DISPATCH.json` and `ROOT_FREEZE.json`. At initial verification, controller PID 1873742 owned model PID 1873763 and pilot PID 1873850; both model slots were generating. These PIDs are historical dispatch evidence, not a perpetual claim that the run remains live.

## Verifier context correction during the pilot

The first generated candidate exposed a service-context issue: Bubblewrap failed with `loopback: Failed RTM_NEWADDR: Operation not permitted` inside the default user service, although the same frozen synthetic checker passed when invoked from Codex. A controlled CPU diagnosis showed that the Codex AppArmor profile explicitly permits user namespaces. The default service context failed at concurrency one and two; a separate service with `AppArmorProfile=chatgpt` passed at both concurrency levels.

A finite, separate host checker now runs under that profile and retains Bubblewrap's `--unshare-net` isolation. It checks only the exact frozen generated source against the same training inputs, saves source/receipt/input/checker hashes in `HOST_TRAINING_RECHECK.json`, and never repeats a model call or supplies feedback to ongoing generation. The original receipts remain unchanged. The dashboard uses a recheck only when all bindings match, and otherwise reports verifier infrastructure errors as not evaluable rather than semantic model failures.

The diagnosis and actual checker dispatch are saved as `APPARMOR_DIAGNOSIS.json` and `HOST_CHECKER_DISPATCH.json`. Use the same profile for future CPU checker workers; restarting the active model service was unnecessary.

## Final result

All five planned model requests finished. Three returned complete programs, and none passed all training examples. Two exhausted the 32,768-token generation allowance without code. The third task's missing-note condition remains an abstention, not an additional model failure. This is **zero training-verified candidates**, not an official ARC score.

| Task | Condition | Request seconds | Outcome |
|---|---|---:|---|
| `16b78196` | train_only | 490.2 | 32K generation limit; no code |
| `16b78196` | train_plus_early_notes | 48.3 | Code delivered; training mismatch |
| `2d0172a1` | train_only | 497.6 | 32K generation limit; no code |
| `2d0172a1` | train_plus_early_notes | — | No notes available; no request |
| `4c7dc4dd` | train_only | 26.2 | Code delivered; training mismatch |
| `4c7dc4dd` | train_plus_early_notes | 106.6 | Code delivered; training mismatch |

Reported usage was 29,126 prompt tokens and 79,293 completion tokens: **108,419 total**. The controller completed in 627.45 startup-inclusive seconds; the separate training checker settled by 627.91 seconds. Both owned units are inactive with successful exit status, and the owned model server stopped. Startup used a warm filesystem cache. Conditions shared the two model slots, so request times are diagnostic rather than isolated end-to-end speed comparisons.

The early notes accelerated code delivery on one task but did not provide the missing rule. On the other paired task, adding notes took longer and still failed training. With only two pairs and incomplete teacher context, this does not establish a general effect size. **Do not promote a one-call 9B handoff from these early notes.** Keep the queued early-draft experiment with iterative training feedback and the separate complete-pseudocode coder comparison; they test materially different mechanisms. Do not repeat this tiny pilot with additional seeds before those stronger tests produce evidence.

`ROOT_FINAL_AUDIT.json` binds the final generation receipts to the host rechecks and records actual server/checker shutdown. Generation censoring, missing context, infrastructure errors, and semantic training mismatches remain distinct in the retained artifacts.
