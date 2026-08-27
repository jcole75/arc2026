# Full holdout30 c8 launch preflight and stop contract

Status: frozen but not launched. Select exactly one candidate only after both mirrored confirm15 rolling queues are terminal and independently compared.

## Candidate artifacts

| Candidate | Plan | File SHA-256 | Canonical plan SHA-256 | Settings SHA-256 | Planned remote root | Planned dashboard |
| --- | --- | --- | --- | --- | --- | --- |
| precommit 24K | `docs/experiments/full30_c8_pre24k_launch_plan_20260827.json` | `472b8f0ad74211ebccfd3e604e583a8acdd0038977c27c0b3891f0f92a901c7c` | `ab99e480cfc9987fefccfeaeac79afda1e605c64698bdc881ed8745aa5cb0158` | `622a7e6bb3ffbdc8505616764c6f25e08b8cc3d4ecbff288b8879724acbbbf8a` | `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre24k_compat_xhigh_c8_20260827` | `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-selected-full30-pre24k-compat-xhigh-c8-20260827.html` |
| precommit 32K | `docs/experiments/full30_c8_pre32k_launch_plan_20260827.json` | `cc53d9472ffb3223ef145148025f26e514b5ee57e90b46752eebb2d3ee1f2c21` | `f99770a327f1b6ad3f79d0895c3dd9912b5f4a832fbdca8e13a1f728ed40adf9` | `9a6feb908d976796b64d220c404222d0c64ead73082c1f96ecdb92c44e36bf45` | `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre32k_compat_xhigh_c8_20260827` | `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-selected-full30-pre32k-compat-xhigh-c8-20260827.html` |

The matching dashboard-settings files use the same basename with `_dashboard_settings_20260827.json`; their file SHA-256 values are `e675887743bb181fc616f5e4f95114fcdfc46852c8be62ee73543cb371befc92` (24K) and `ce686ca4d9d402302bc944d7af399c83a39985e8cccb4e13b7dbdae5a12340e9` (32K). The two runtime argv arrays are byte-for-byte equal except for the value of `--precommit-output-limit` (`24576` versus `32768`). Both plans contain the same 30 challenge-order task IDs and target global concurrency 8. The orchestrator supplies each child only the managed `--allowed-task-ids`, `--concurrency 1`, output, records, and scratch flags.

## Immutable data and runtime contract

- Challenges: `dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json`, SHA-256 `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c`, exactly 30 tasks / 50 label-free test inputs.
- Planned empty NVARC path: `eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json`, copied byte-for-byte from the rolling empty input, SHA-256 `50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e`. It must contain 30 tasks / 50 rows, with both attempts equal to the runner's `[[0]]` placeholder, and the runner must report `empty_both=50`, `kept_both=0`.
- Remote source hashes required on the selected host: fallback runner `858ec74a47813bca157ec4e4fc8f452f990b7e6f892851b6ac49be30b6c45607`; evaluator `79c9e43a4de5a0d63b95f488568137c47c0dc29677b5939c87cb12d569c0b354`; queue orchestrator `82edc2b09863ebc14433f3eebc1b0f289b1fbd5a5025f5bf82f127f6785dcec4`; OpenCode runner `ea8c2ce2e0eca73f911319f0b0da5bdfe15947f33668f2fcc70a30668f7a4f95`; runtime helper `59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3`; parser `95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0`.
- Common model/protocol: `qwen38-nvfp4`, `xhigh`, 65,536 context, 32,768 solver output, unrestricted precommit reasoning, no precommit format repair, 14,400-second precommit and solver stages, one-second recovery and final-candidate stages, 8,192 direct output, 12,288 direct-candidate output, 2,048 final-candidate reasoning, `airv-mode=single`, no tool-first, no precommit feed, no reconcile flags, bubblewrap sandbox, isolated networking.

## Mandatory preflight

1. Independently score both complete mirrored confirm15 arms at top-1/top-2, including matched task points, query hits, task seconds, wall time, errors, and a second score that excludes every task with `solver_output_inspection_attempts`. Select 24K or 32K from this frozen evidence; do not modify either candidate plan after seeing full30 labels.
2. Choose a host only after its entire rolling queue is terminal. Verify no fallback evaluator, queue orchestrator, or OpenCode child from any run remains. Verify vLLM is healthy at zero running / zero waiting requests; preserve it.
3. Verify the selected planned root and dashboard names do not exist. Never overwrite or resume a different command under these roots.
4. Copy the selected tracked plan and matching dashboard settings to the host. Copy the existing rolling empty NVARC artifact to the planned empty path. Recompute every plan, data, source, and settings hash above.
5. Parse the plan with `load_plan`, assert 30 unique task IDs in exact challenge order, assert 50 expected queries, and assert neither argv contains an orchestrator-managed flag, task-panel flag, solution path, checkpoint path, external URL, or non-isolated network setting. Confirm the two frozen argv arrays differ only at the precommit-cap value.
6. Run `py_compile` on the fallback runner, evaluator, orchestrator, OpenCode runner, runtime helper, and parser. Confirm `/home/ubuntu/.opencode/bin/opencode`, `/usr/bin/bwrap`, and `http://127.0.0.1:8000` are healthy without restarting the server.

## Launch and dashboard contract

Launch the selected plan through `scripts/orchestrate_opencode_experiment_queue.py` with its planned output root, `orchestrator.state.json`, `orchestrator.pid`, and a dedicated `orchestrator.run.log`. Initial validation must show 8 running jobs, 22 pending jobs, zero complete/failed jobs, plan hash equality, and vLLM at 8 running / 0 waiting requests.

The dashboard must read the selected arm's `aggregate.records.json` and `aggregate.final.json`, the orchestrator PID, per-task scratch symlinks, and the matching frozen dashboard settings. It must list all 30 task IDs and use this completed reference:

`/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-best44-compat-xhigh-ctx65-out32-fullc30-c8-20260826.json`

Run the watcher as a persistent user service with five-second refresh. Display the label-safe official task-macro top-1/top-2 score, query hits, task/view timing, failures, vLLM health, sandbox audit, and a separately computed strict no-test-execution lower bound that removes the task points of any task with a recorded solver-output inspection. Inspection is a prompt-compliance caveat, not evidence of label access.

## Stop and recovery gate

- Score gate: only after at least 8 matched completed tasks, matched reference top-1 or top-2 points at least 2.0, and historical ease at least 0.8, recommend a scoped evaluator/orchestrator stop if both actual/reference top-1 and top-2 ratios are strictly below 0.5. Use the label-safe official score for this preregistered gate and report the strict lower bound beside it.
- Health gate: do not stop for a long but active stage inside the configured 14,400-second limit. Escalate immediately for an absent orchestrator PID, failed job growth, stale aggregate/checkpoint output, sustained vLLM errors, or waiting/preemption runaway. Preserve completed per-task records.
- Any stop is scoped to the selected orchestrator and its descendants. Never stop or relaunch vLLM. If the orchestrator dies without a valid terminal aggregate, diagnose first and resume only with the exact same plan/root/state after its plan and command hashes verify.
- Natural terminal requires 30 terminal task jobs, 50 query rows, a valid final aggregate, independent task-macro rescoring, per-task timing/error accounting, and a complete sandbox/solver-output-inspection audit before archive or production recommendation.
