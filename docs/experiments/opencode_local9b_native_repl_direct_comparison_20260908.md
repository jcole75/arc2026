# Local 9B direct native-REPL diagnostic — final training accounting

**Generated:** 2026-09-08T23:25:25.877158Z UTC
**Scope:** the two public-training tasks `332efdb3` and `d4c90558`, one local Qwen3.5-9B run per arm, `c2`, paired generation seed `20260910`. Query labels were not provided and no public accuracy claim is made.

The machine-readable receipt is [FINAL_TRAINING_ACCOUNTING.json](/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_direct_20260908/FINAL_TRAINING_ACCOUNTING.json), SHA-256 `8a86bbc40a75958c7cc58eb0b52836a2e705a6e3f297259b5a20a8d62472d150`.

## Direct run evidence

The direct arm terminated with exit code 0 and status `complete`. Its startup clock was written before cold model launch. `SERVER_READY.json` was observed 6.133722 seconds after `STARTED.json`; terminal startup-inclusive wall was 429.353579 seconds, leaving 423.219856 seconds after readiness. Both records were training-verified and `training_ok_final=true`.

`NATIVE_ADOPTION_RECEIPT.json` records eight completed native REPL cells with no returned errors: two for `332efdb3` and six for `d4c90558`. The records also report zero recursive helper calls on both tasks. This is evidence that the direct native tool was actually exercised; it is not an accuracy or general speed result.

The direct SQLite accounting counts one assistant message once when that message has a `tokens` object. It includes `cache.read` separately and therefore is not interchangeable with the stage `model_result.usage` totals, which omit cache reads. The direct totals are:

| Task | Solver seconds | Assistant messages with usage | Native cells | Uncached prompt | Cache read | Completion | Total including cache |
|---|---:|---:|---:|---:|---:|---:|---:|
| `332efdb3` | 86.20 | 9 | 2 | 11,817 | 79,494 | 2,714 | 94,025 |
| `d4c90558` | 421.60 | 22 | 6 | 42,693 | 326,133 | 30,224 | 399,050 |
| **sum of task rows** | **507.80** | **31** | **8** | **54,510** | **405,627** | **32,938** | **493,075** |

Task seconds are concurrent `c2` solver durations; they are not an alternative run-wall measurement. The total is a completed-assistant-message lower bound: messages without usage and any missing usage from an interrupted generation are excluded. Reasoning-token fields were zero in these SQLite sessions.

## Fixed pair comparison

The fixed pair used fresh model processes with the same model bytes, panel, seed, context/output budgets, sandbox route, and `c2`; the pair remains a single-repeat diagnostic. “Appended” means the earlier appended native-tool prompt. Its immutable accounting shows **zero actual native REPL calls**, so it is not evidence of native-tool adoption.

| Arm | Startup-inclusive wall | Ready time | Post-readiness wall | `332efdb3` sec | `d4c90558` sec | Native cells | Total including cache |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct native tool | 429.354 s | 6.134 s | 423.220 s | 86.20 | 421.60 | 8 | 493,075 |
| Appended tool prompt, zero adoption | 1,632.636 s | 12.250 s | 1,620.385 s | 115.35 | 1,616.98 | 0 | 2,724,362 |
| Disabled-tool control | 536.784 s | 48.385 s | 488.399 s | 31.03 | 487.93 | 0 | 707,937 |

Against the disabled control, the direct arm is 107.431 seconds (20.014%) lower in startup-inclusive wall. Readiness accounts for 42.251 seconds, or 39.329% of that wall difference. Post-readiness wall is 423.220 versus 488.399 seconds, a 65.180-second (13.346%) reduction. The task directions are mixed: direct is 55.17 seconds slower on `332efdb3` (86.20 versus 31.03) and 66.33 seconds faster on `d4c90558` (421.60 versus 487.93). The aggregate wall difference therefore does not establish a causal native-interface speed advantage.

Direct uses 493,075 measured tokens including cache versus 707,937 for control, a 30.350% reduction in this two-task trace. Direct versus the appended zero-adoption arm is 73.702% lower wall and 81.901% fewer measured tokens, but that comparison also changes the sampled trajectory and has different startup/order behavior; it is diagnostic context, not a clean interface ablation.

## Provenance and limits

Primary immutable evidence:

- Direct terminal: `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_direct_20260908/TERMINAL.json`, SHA-256 `d9f6eee22cb6aacc13afab1c3271486f7d5b35fa71173b1671c4c37906793c87`.
- Direct records: `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_direct_20260908/pilot/records.json`, SHA-256 `1e4599776f51f64e08db010a0b464088a9e8748b016dbf5b18290557653afd54`.
- Direct native adoption receipt: `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_direct_20260908/NATIVE_ADOPTION_RECEIPT.json`, SHA-256 `5e312e4b08a2b41357814b13928d03f339af0c86a2674a3a7c5d2c51ae086032`.
- Direct SQLite databases: `scratch_332efdb3` SHA-256 `78b060f4b286e5e7d9ff5c66f0b9fa6606b3693aa9e30876355bb89b166d7bd7`; `scratch_d4c90558` SHA-256 `c8318ab547dce26d8820f2095658201a972757eee5ce1516571758360c94fbd4`.
- Fixed pair comparison: `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_pair_20260908_fixed/COMPARISON.json`, SHA-256 `9288ab9d5af20902d5abb9f6d6454fd53b6aa28d6dfe28d8d308c928ed5198e7`.

This is a two-task, one-seed training diagnostic. It does not measure hidden/public-test accuracy, establish a promotion gate, or isolate native REPL causality from startup readiness, prompt wording, trajectory sampling, arm order, or per-task difficulty.
