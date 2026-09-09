# Recovered 27B coder tail audit

This is a bounded, read-only audit of the two unfinished coder tasks in
`opencode_rlm_pseudocode_recovery_coders_random15_20260909`:
`2d0172a1` and `faa9f03d`.  The audit cutoff was 2026-09-09 09:09 UTC.  It
used the remote OpenCode SQLite databases in read-only URI mode and remote
`stat`/SHA-256 reads only.  It did not read task labels, grids, scores, or
full captured trajectories, and it made no changes to the task directories.

Remote source of evidence:

```text
ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/coder27
```

The two sessions use OpenCode 1.18.23 with `qwen38-nvfp4`, variant `xhigh`.
OpenCode's `llama.cpp` provider name is only the local OpenAI-compatible
provider alias; the pinned remote model server is the vLLM NVFP4 container.
The bundle's remote validation records the `vllm` server argv, image
`sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d`,
and served model `Qwen3.8-27B-NVFP4`.

## Current bounded evidence

| task | session window (UTC) | DB parts | assistant / tool parts | auto compactions | tool errors | latest solver evidence |
|---|---|---:|---:|---:|---:|---|
| `2d0172a1` | 07:45:45.523–09:07:28.045 | 427 | 87 / 84 | 15 | 3 | `solver.py`, 6,810 bytes, mtime 09:07:27.852, SHA-256 `867f892fca13142839385ee32777fa08dfa51195126e36ae683b9cb935c2cf4e` |
| `faa9f03d` | 07:45:45.696–09:08:56.410 | 533 | 118 / 107 | 24 | 9 | `solver.py`, 10,712 bytes, mtime 08:22:06.006, SHA-256 `545b6f3cb4cfa1cc4f00abbefb16540779d58097eff00895f2ca05fcff71a747` |

All recorded compactions were automatic and had `overflow=false`.  The
compaction intervals were 193.542–441.954 seconds for `2d0172a1` (median
291.759 seconds) and 62.003–572.299 seconds for `faa9f03d` (median 156.111
seconds).  The last compaction was 09:05:42.934 for `2d0172a1` and
09:06:56.022 for `faa9f03d`; each was followed by a normal `step-start`.
This is context churn, not evidence of a crash or an overflow failure.

`2d0172a1` did eventually move from its earlier stub into a real solver late
in the observed tail.  Its workspace helper sequence was:

| file | bytes | mtime UTC | SHA-256 |
|---|---:|---|---|
| `.cache/analyze.py` | 3,239 | 07:57:04.936 | `34ed1ebcc85ded00eebee632e9f9614f8e1171dbd76e01efe94fc8a3bbff33f8` |
| `.cache/analyze2.py` | 3,188 | 07:58:51.249 | `db269c3e382175e94dc27d3b0720678fefbe584c636f1c88910dff81e4c16fd8` |
| `.cache/analyze3.py` | 1,953 | 08:01:42.238 | `b855088070ed1a2a4030cda41d5f110da6e0c06fb9af48afa6b129354676b2ed` |
| `.cache/analyze4.py` | 1,809 | 08:05:37.233 | `7c57363e38a33e6121af3dcecd62c461b7e24bf6e681fde36896ddbdfd418cf1` |
| `.cache/dump.py` | 388 | 08:10:17.706 | `7d8d7bc72ee299f1663b15363e78289d93f242f2f04c69042c2f0bfb3c5ed92c` |
| `.cache/dump_out.py` | 411 | 08:14:16.946 | `6ccc79ddd37f28d28e91f02daf3be81f8218d73dca27b3b13d567adcce2ab98f` |
| `.cache/full.py` | 4,934 | 08:32:27.803 | `49c0d18125ab2bd174597b9f35982fefd2d325cc80b0fbda229492a76cf82a5a` |
| `.cache/measure.py` | 4,821 | 08:37:20.695 | `cf3246d970d2e4160a5114cdd74caa725fc9e8f538d3d1b3a15a3e2cc198cd9b` |
| `.cache/edges.py` | 4,481 | 08:40:30.354 | `d43d216eaa063a820b5b9228b4b50147ed4b15257a092ef8aa722b3202e2274b` |

The database then records the final solver write at 09:04:13 and solver
edits through 09:07:26.  Thus its tail was a long analysis/debug phase, but
it did produce a current solver before the audit cutoff.

`faa9f03d` wrote and edited `solver.py` at 08:21–08:22, then concentrated on
the separate `_solver_dbg.py`.  That debug file was 16,935 bytes at 09:06:55,
SHA-256 `58af761931680ad3ea6443e0fa1f650609e0f4669361e001fea4ed30dbb739e3`.
The database records 22 edit calls for this task, including two failed edit
contexts; no later `solver.py` update appears in the bounded audit.  This is
consistent with a repeated tuning/debug loop after the first implementation.

## Failure and handoff signals

The tool failures are small in count but point to avoidable wasted turns:

| task | permission failures | lookup failures | edit-context failures |
|---|---|---|---:|
| `2d0172a1` | one `bash` and one `write` attempt under `tmp/opencode` | one `glob`/ripgrep lookup | 0 |
| `faa9f03d` | one `bash` and one `write` attempt under `tmp/opencode` | two `glob` plus three `grep`/ripgrep lookups | 2 |

Both permission failures have the same harness pattern: a diagnostic scratch
operation targets the denied `tmp/opencode` area.  Workspace writes otherwise
complete.  The two failed edits in `faa9f03d` are context/match failures on
`_solver_dbg.py`, followed by successful edits to the same file.  A bounded
scan of top-level part/event keys found zero `handoff`, `delegate`, or
`subtask` markers in either database.  That is evidence about persisted
metadata only; it does not prove that the model never mentioned handoff-like
ideas in text.

## Recommended next intervention

Use one factor on the next matched recovery attempt: change only the scratch
path contract so all diagnostics are written under the task-owned workspace
(for example `/workspace/.cache` or the already allowed workspace
tool-output directory), and explicitly prohibit `/tmp/opencode` and
`tmp/opencode`.  Keep the model, prompt, context, compaction policy, and
evaluation protocol fixed.  This directly removes the repeated permission
failure without changing the solver task.

Separately, the host observer should flag a task for review when it has no
`solver.py` write for a bounded interval or repeatedly edits the same debug
file.  That is an operational tail guard, not part of the one-factor score
comparison; it prevents another long debug loop from consuming the remaining
GPU window.
