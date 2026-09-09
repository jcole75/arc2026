# Native REPL appended-prompt diagnostic result — 2026-09-08

The corrected native-tool arm completed both public-training tasks with training-verified solvers in **1632.636 seconds (27.211 minutes)**, including model startup. It made **zero native REPL tool calls**. The matched disabled-tool control also passed both tasks in **536.784 seconds (8.946 minutes)**. The native arm took **3.04 times as long** and generated **3.09 times as many measured completion tokens**. This single paired diagnostic does not support promotion of the appended native-tool configuration.

| Public-training task | Native seconds | Control seconds | Training verification (both) | Native tool calls | Native / control measured tokens |
|---|---:|---:|---|---:|---:|
| 332efdb3 | 115.35 | 31.03 | pass | 0 | 53,999 / 36,682 |
| d4c90558 | 1616.98 | 487.93 | pass | 0 | 2,670,363 / 671,255 |

The first task used the persistent REPL through Bash. Native-tool non-use therefore does not mean all analysis was stateless. The larger task used111 tool calls and107 build messages plus7 compaction messages with recorded usage. Its final reasoning capture was208,104 characters. This establishes successful artifact delivery but no native-tool adoption.

The appended instruction followed an earlier Bash REPL example. A separate direct-interface prompt ablation started automatically after the completed native/control pair; it preserves tool implementation and reasoning/helper budgets. See `opencode_native_repl_direct_prompt_20260908.md`. These two training tasks are diagnostic only and cannot demonstrate the public-eval target.

## Token accounting correction

Counting each SQLite assistant message once gives **2,724,362 measured tokens**:269,740 uncached prompt tokens,2,335,132 cached prompt reads, and119,490 completion tokens. Cache writes were0. These totals include build and compaction messages and exactly reconcile against each message's reported total. They remain a lower bound because interrupted final generation may lack usage.

The earlier fallback `usage.total_tokens` was389,230 because it omitted cached input. Raw live event totals also omit some compaction messages. Those counters cannot be compared as identical full-token totals. Scores and wall times are unchanged. The bound receipt is `FINAL_TRAINING_ACCOUNTING.json` in the corrected native run root; original records are preserved with SHA2569a2418d5a25a2d704123604cfd2d499d29f6df0dd8ccc24d344f4a87bd6d03fb.

The older Landlock diagnostic took1374.891s, but used a different sandbox route and is not the timing control. Both failed systemd-parent attempts remain explicitly integration-invalid. The valid pair used the same model bytes, seed, context/output budgets, concurrency, sandbox route and training tasks, with fresh model processes. Native startup took12.250s and control startup48.385s, so a faster native model startup did not prevent its overall slowdown. Prompt/tool-set changes alter the sampled trajectory even with the same seed; this is one paired observation, not a replicated effect estimate. The immutable pair comparison is `/media/jcole75/8T/arc2026-runs/opencode_local9b_native_repl_pair_20260908_fixed/COMPARISON.json`.

Control totals independently reconcile at707,937 measured tokens:54,719 uncached prompt,614,525 cached prompt reads and38,693 completion. Both arm totals count assistant messages once, including compaction, and retain the interrupted-generation lower-bound caveat.
