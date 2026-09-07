# Uppercase borders and punctuation: frozen wave 2

User-requested next experiments, staged on the existing GH200. The two treatments are uppercase A-J on outermost rows/columns with lowercase a-j inside, and punctuation `.,:;!?@#$%` for colors 0-9. No cells or boundary markers are added. Case does not alter color. Integer Python fixtures and verification remain unchanged.

On the original 16-task panel's 113 visible boards, digits use 20,115 tokens, mixed border case 9,681 (51.9% saved), and punctuation 8,006 (60.2% saved). Mixed case compresses less than uniform lowercase or uppercase. These are tokenizer measurements, not quality, throughput, or total inference usage. Full prompt and board counts on the new panels are recorded separately in `opencode_encoding_wave2_token_counts_20260905.json`.

## Frozen scope

`opencode_encoding_wave2_plan_20260905.json` records all choices. Fresh training-source screening uses the next 16 IDs from the existing fixed eligible hash order after prior collection/training exclusions and both earlier encoding splits. Exact visible-task duplicates with the earlier encoding panels were also checked. The unused second fresh 16-task panel stays reserved.

Then all three arms run on the same evaluation15 panel as wave 1: the 15 smallest visible-cell public ARC-AGI-2 evaluation tasks outside holdout30. Both candidates advance regardless of screening accuracy. Their prompts are fixed before wave 2 starts. Reused evaluation15 results are exploratory transfer evidence, not independent confirmation or full-evaluation accuracy.

Each stage runs digits, border_case, punctuation in that order for replicate 0 and again for replicate 1. Streaming request seeds are 20260905/20260906; original nonstreaming host finalization retains seeds 1/2. Original OpenCode, Qwen3.8-27B-NVFP4, four workers, and the startup-inclusive 3,600-second arm budget remain fixed. Twelve arms total. The paired gate is reported diagnostically; no automatic promotion or deployment follows this wave.

## Isolation and delivery

Only the runner's encoding functions and publication observer differ from the copied retry1 runtime. All 1,000 public training tasks produced byte-identical old-encoding prompts before/after the change. CLI encoding choices already derive from the encoding registry. Existing frozen bundles and queued wave-1 evaluation work were not modified.

The new launcher waits for the observer to acknowledge a coherent final snapshot before cleanup. The observer samples after seeing GENERATION_FROZEN, so an active parent queue cannot suppress the final capture. Receipts preserve actual observation times; observations after the cutoff remain excluded. Existing receipts are not rewritten.

Runtime manifest SHA256: `9250f5591d666838d913c4fa88a1bfcfd768f4d551c7884ea12d640bd72d870b`.

Coordinator manifest SHA256: `2775e03b785226485818d4146ce76d9d42d194c2aa696bbdbe2ae9d1df379dd8`.

Local frozen coordinator: `eval_out/opencode_board_encoding_wave2_coordinator_20260905`. Local service: `arc-opencode-encoding-wave2-coordinator-20260905.service`. It waits for successful completion of `arc-opencode-encoding-eval15-coordinator-20260905.service` and its COMPLETE receipt before launching. It fails closed if that dependency fails. Each remote arm also requires an idle GPU and stopped owned model container before starting.

Remote runtime: `/home/ubuntu/arc2026-staged/opencode-board-encoding-wave2-runtime-20260905`. Remote input-only bundles: `opencode-board-encoding-wave2dev-20260905` and `opencode-board-encoding-wave2eval-20260905` under the same staging directory. All three remote manifests verified after transfer.

Local archive: `/media/jcole75/8T/arc2026-runs/opencode-board-encoding-wave2-20260905`. Complete captures, snapshots, local scores, and protocol assessments are archived by the coordinator. Query solutions remain local. Per-completed-task viewer scoring follows the existing user-authorized visibility amendment and is not sent to the learner.

## Verification and dashboard

Roundtrips and border placement verified for singleton, single-row, single-column, two-row, two-column, and 30x30 boards. Workspace tests preserve integer training fixtures and omit query inputs. The observer test covers final capture while the queue unit stays active. Assessment and dashboard tests pass.

The dashboard at `http://127.0.0.1:8792/grouped.html` now has separate wave-2 training and evaluation cards, source descriptions, task detail routing, live official-equivalent top-1/top-2, and reported token totals/per-item counters. Browser inspection confirmed all twelve queued cards and their task/query counts. A queued task detail response exposed its challenge and no query targets.

At staging completion, the coordinator was active and waiting; no wave-2 inference quality result existed yet.
