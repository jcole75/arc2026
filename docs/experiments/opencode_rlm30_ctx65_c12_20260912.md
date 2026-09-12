# GH200 RLM public-eval30: 65k versus 262k root context (2026-09-12)

The frozen 65,536-token root-context c12 run `opencode_rlm27_ctx65k_n30_c12_seed1846_20260912` was **budget-censored at 3,603.27 seconds startup-inclusive**. Its hash-consistent saved submission scored **7/40 test outputs (17.5%) top-1 and top-2**. Nine task groups completed, 21 were admitted, 12 remained in flight, and nine were never admitted at cutoff. The panel challenge SHA-256 was `89d09a4dbdbbe5c512fae2e58457443620fb5b39fba6a7da983980869b937eea`; the fixed seed and solver policy matched the prior c12 run apart from root context. Unfinished or unadmitted outputs score zero in the full 40-output denominator.

| Same-panel GH200 policy | Context | Concurrency | Correct outputs, top-2 | Tasks complete | Charged wall | Correct outputs/hour |
|---|---:|---:|---:|---:|---:|---:|
| RLM, this run | 65,536 | 12 | 7/40 | 9/30 | 3,603.27 s | 6.99 |
| RLM, prior matched c12 | 262,144 | 12 | 9/40 | 21/30 | 3,603.26 s | 8.99 |
| Original code control | 65,536 | 15 | 9/40 | 30/30 | 3,321.63 s | 9.75 |

The [top-2 score-over-time chart](</media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c12_seed1846_20260912/score_timeline_top2.png>) shows all three output-weighted curves. The smaller context tied the prior c12 RLM run at 5/40 around minute 38 but fell behind as task turnover slowed. Ready time was 292.69 seconds, so the task throughput gap is not explained by a large startup difference. The observer saw all 12 slots occupied in 209/209 observations while queued tasks remained, yet only 21 tasks were admitted. Slot occupancy does not prove useful GPU work or solver progress.

An audit of the archived HTTP streams recovered the final SSE usage object for most captured requests. These totals include preflight, completed-task, and in-flight requests, and are **lower bounds**, since 37/1,742 requests in the 65k run and 45/1,231 in the 262k run lack usage. The audit artifacts are [65k HTTP usage](</media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c12_seed1846_20260912/HTTP_USAGE_AUDIT.json>) and [262k HTTP usage](</media/jcole75/8T/arc2026-runs/opencode_rlm27_fc_thinking_repair_n30_c12_seed1846_20260912/HTTP_USAGE_AUDIT.json>).

| Matched c12 run | Captured requests | Prompt tokens, lower bound | Completion tokens, lower bound | Total tokens, lower bound | Total per 30 panel tasks, lower bound |
|---|---:|---:|---:|---:|---:|
| 65k context | 1,742 | 42,002,020 | 1,753,247 | 43,755,267 | 1,458,509 |
| 262k context | 1,231 | 108,511,799 | 1,521,248 | 110,033,047 | 3,667,768 |

The 65k run's captured total was about 60% lower, chiefly from shorter replayed prompts, but it issued 42% more requests and generated 15% more completion tokens. Its lower token bill did **not** translate to higher scored throughput: 7/40 versus 9/40 outputs in one startup-inclusive hour. The per-panel-task column divides by all 30 tasks and is not a per-completed-task estimate.

The run is not a natural-completion score. The host-only `OFFICIAL_QUERY_SCORE.json` directly rescored the saved submission (SHA-256 `d0a9e53d9ed6b8d688206df3387ab9376824f020aeb06ce0f165279e3d0403d3`) and found it consistent with the record journal; its terminal score point is at the full charged wall. The archive's `FINAL_ARCHIVE_RECEIPT.json` has `status=complete`, `returncode=0`, and the remote `TERMINAL`/`BUDGET_RESULT.json` reports `budget_censored`. Per-task admission times and censoring are in [admission_timeline.json](</media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c12_seed1846_20260912/admission_timeline.json>); the workspace-start timestamp is a proxy and completion is first observer sighting within 15 seconds.

**Decision:** Reducing root context to 65k did not improve points/hour on this matched one-seed comparison, despite the token saving. The c15, 65k follow-up was already frozen and started automatically after this run; it tests whether increased concurrent task capacity recovers turnover. Do not treat a one-seed score difference as proof of a universal context effect. The c15 run now has a read-only 15-second vLLM metrics sampler to preserve token counters, request queue, KV use, and preemptions through its cutoff. The c12 run lacks a complete terminal token-counter series; the live 26.65-million-prompt-token observation during its run was a snapshot, not a total-token claim. The archived HTTP audit above supplies a separate lower bound.

This is a host-scored public-evaluation subset, not a Kaggle hidden-rerun score, a four-L4 calibration, or success on the 40%/half-time gate.

The requested HTML result email with the inline score-time chart was sent to the account owner; Gmail message ID `1a0970a2ff02e9d4`.
