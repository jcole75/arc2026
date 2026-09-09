# 27B autonomous RLM: early artifact audit

Interim snapshot of 7 completed tasks. No query-answer files were read. The active run is unchanged.

| Task | Task seconds | First observed solver change | Output tokens | Tool calls |
|---|---:|---:|---:|---:|
| 4c7dc4dd | 1956.0 | 1954.5 | 111,633 | 27 |
| 58490d8a | 654.8 | 653.2 | 33,029 | 13 |
| 8e5c0c38 | 3124.3 | 3123.5 | 184,470 | 34 |
| 981571dc | 2662.6 | 2661.3 | 154,908 | 55 |
| aa4ec2a5 | 1495.2 | 1493.4 | 84,354 | 27 |
| db695cfb | 730.8 | 729.8 | 37,403 | 15 |
| dd6b8c4b | 973.1 | 971.2 | 52,855 | 16 |

Every observed first solver change passed the training verifier. The watcher then stopped the task within roughly two seconds. In this completed subset, delayed answer availability is dominated by work before delivery of the first solver, rather than repair after delivery or a slow stop-on-pass watcher.

The model generated tens to hundreds of thousands of tokens across native steps before delivering a solver. A separate prompt ablation should invite saving a runnable first hypothesis and refining it against the unchanged training verifier, while retaining the existing context/output settings. Do not impose a tiny cap or interpret these completed-only observations as a profile of the unfinished tail.

The native-compaction continuation fix remains a separate matched experiment. Do not add this prompt change to that pair. A training-only first-write measurement can distinguish earlier executable hypotheses from merely shorter prose; official scoring remains host-side.

Receipt: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/ROOT_EARLY_ARTIFACT_AUDIT_20260909.json`
Records snapshot SHA256: `844428fc9a7dda98d039a106d71173bf05c05bf89cfcd5c6127b8d449aab3360`

## Tool-use friction found in a completed trajectory

Task `981571dc` repeatedly reread README, tests, and the unchanged solver stub. Two explicit `read` calls failed after the model wrote analysis files to `/tmp/grids.txt` and `/tmp/opencode/grids.txt`; it then printed the grids through the REPL instead. The tool traces mark both reads as errors, with no returned error text. The harness separately sets OpenCode `external_directory=deny`, so an external-path read restriction is a plausible explanation; this trace alone does not prove a missing file or separate REPL filesystem.

Future workspace instructions should make the supported file location (`/workspace`) clear and preserve useful REPL state across compaction. Do not weaken sandbox isolation to work around an unconfirmed error. This observation does not authorize changing the frozen active run or the matched native-continuation pair.
