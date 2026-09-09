# ARC difficulty-screen pilots — 2026-09-09

This report audits four completed, label-safe difficulty-screen runs on the fixed development15 panel. The panel contains 15 tasks and 20 visible query inputs, with SHA-256 `6d8f558ba852863deccdbcec413dae7ec32862efd1e3d32c05b4d1608a070e83`. Every run retained one receipt per task in the frozen task order. The screen prompt exposed training pairs and query inputs only; it did not read query outputs, execute solver code, or score predictions.

The screen estimate is a forecast of the expected fraction of a future executable solver's query items solved within the stated solver budget. It is not a solver result, an official score, or evidence that routing a task to the solver will succeed.

## Results

| Run | Transport / target | Seed, concurrency | Runner wall time | Tasks | Token lower bounds | Result | Invalid responses |
|---|---|---:|---:|---:|---:|---|---|
| Local 9B, full reasoning cap | `qwen35-9b-local-triage` / `qwen38-nvfp4` on GH200 | 20260909, c4 / target c15 | 347.45 s | 0 complete, 15 abstain | 78,726 prompt + 61,440 completion = 140,166 | Full coverage, but no usable estimates | All 15 stopped at `length` with 4,096 completion tokens |
| Local 9B, reasoning budget 1,024 | `qwen35-9b-local-triage` / `qwen38-nvfp4` on GH200 | 20260909, c4 / target c15 | 210.92 s | 7 complete, 8 abstain | 78,726 prompt + 34,733 completion = 113,459 | Seven structurally valid JSON forecasts | Five `length`; three `stop` responses were not JSON |
| Qwen 27B, seed 20260909 | `qwen38-nvfp4` on GH200 | 20260909, c15 | 84.77 s | 0 complete, 15 abstain | 78,831 prompt + 61,440 completion = 140,271 | Full coverage, but no usable estimates | All 15 hit raw API `length`; message `content` was `null` and reasoning was separate |
| Qwen 27B, seed 20260910 | `qwen38-nvfp4` on GH200 | 20260910, c15 | 73.76 s | 0 complete, 15 abstain | 78,831 prompt + 61,440 completion = 140,271 | Full coverage, but no usable estimates | All 15 hit raw API `length`; message `content` was `null` and reasoning was separate |

The 1,024-token local judge produced valid forecasts for 7 of 15 tasks. Their reported `solve_probability` values were 0.35, 0.15, 0.75, 0.75, 0.75, 0.45, and 0.15; these are unvalidated model forecasts, with a mean of 0.479 over the seven parseable responses. The eight abstentions cannot be treated as zero-probability forecasts because five were output-length failures and three stopped without the required JSON object.

The full-cap local 9B run spent the entire 4,096-token completion allowance on every task. Reducing the explicit reasoning budget to 1,024 made seven responses parseable and reduced runner wall time from 347.45 seconds to 210.92 seconds. This is an output-contract and throughput observation, not a quality comparison: the sampling and server state were not a controlled paired accuracy experiment.

Both 27B screens had complete task coverage, but none passed the screen response contract. The raw API responses had `finish_reason: "length"`, `completion_tokens: 4096`, `message.content: null`, and a populated separate reasoning field. The frozen screen parser therefore recorded `response message content is not text` and did not manufacture estimates from the reasoning field.

## Runtime accounting

The local 9B server was launched at Unix time `1788965242.158` and became ready at `1788965303.946`, a 61.79-second model startup. The first local screen began at `1788965435.148` and ran for 347.45 seconds. The 1,024-token run began at `1788965822.863` and reused the already-loaded server; its 210.92 seconds is request-runner wall time and does not include another model startup. The 131.20 seconds between server readiness and the first screen start is recorded separately rather than folded into the screen result.

The 27B GH200 server reported 241.15 seconds to readiness, and both seed screens reused that server sequentially. Their 84.77-second and 73.76-second values are screen-runner wall times after the shared startup. No score or throughput claim should add the 27B startup to only one seed or omit it from a deployment-level cost comparison.

## Coverage and limitations

All four reported runs have 15 task receipts, 15 unique expected task IDs, no missing IDs, no duplicate IDs, and the same 20-query panel. The summaries and receipts record `shadow_only: true`, `query_outputs_read: false`, `solver_code_executed: false`, and `sorting_or_routing: false`; the queue result also records `official_score_claimed: false` for the 27B pair.

These runs do not establish task-level accuracy, official top-1/top-2 score, or that a solver should be routed based on a forecast. The 9B run supplies a usable protocol candidate only after the response-budget fix; its forecasts still require a separate label-safe correlation test against completed solver outcomes. The 27B runs first need a response-contract fix that leaves enough budget for the required JSON after reasoning, followed by a fresh screen with a new frozen artifact and provenance.

A separate direct-response artifact at `/media/jcole75/8T/arc2026-runs/opencode_local9b_judge27_screen_development15_20260909_direct` is excluded from the four-run comparison because its recorded requests all failed with connection refused; it has no usable screen responses.

The machine-readable audit is [opencode_difficulty_screen_pilots_20260909.json](opencode_difficulty_screen_pilots_20260909.json).
