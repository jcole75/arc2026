# Full holdout30 pre32K c12 one-factor contract

Status: **frozen and safely armed on GH200B; not yet launched**. This candidate exists only to compare global whole-task concurrency 12 against the already frozen pre32K c8 arm. Its supervisor is waiting for the unchanged rolling queue to terminate naturally; neither the rolling evaluator nor its vLLM server was restarted.

At 2026-08-27 04:24:32 UTC, the replacement procedure below completed while the old c8 supervisor still had two pending arms and the exact rolling process remained PID `472496`, starttime `504436119`. The old waiting supervisor alone was stopped. New unit `arc-gh200b-overnight-full30-c12-32first-20260827.service` is active as PID `922807`; its new state has `restart_count=0`, c12 pre32K pending first at plan SHA-256 `8748fe72...6b15`, and c8 pre24K pending second at `472b8f0a...c7c`. The copied plan and dashboard-settings hashes match this document, the c12 root had no orchestrator state, and the rolling PID/starttime remained exact. Local dashboard unit `arc-gh200b-full30-pre32k-c12-dashboard-20260827.service` is active. This is deployed handoff readiness, not model execution or score evidence.

## Frozen artifacts and one-factor proof

| Artifact | Path | SHA-256 |
| --- | --- | --- |
| c12 plan | `docs/experiments/full30_c12_pre32k_launch_plan_20260827.json` | `8748fe72cf1d879e9614351d1c72b8edc50173a40e267d78ab9c050f921f6b15` |
| c12 canonical plan | canonical sorted/minified JSON | `04703c801a5371e32f9c48a01502dd3194b4ed81e6dd8d77e38b52a494094b5b` |
| c12 dashboard settings | `docs/experiments/full30_c12_pre32k_dashboard_settings_20260827.json` | `2f7d63f34abd3fd63c4b503d0280d1b3fc37842733428d6f0a027355f4afaa08` |
| c12 canonical dashboard settings | canonical sorted/minified JSON | `68c0060c284245a39dc3c6901bbe4b3513ffd4b572702c7994b51867797182d8` |
| c8 reference plan | `docs/experiments/full30_c8_pre32k_launch_plan_20260827.json` | `cc53d9472ffb3223ef145148025f26e514b5ee57e90b46752eebb2d3ee1f2c21` |
| c8 canonical reference | canonical sorted/minified JSON | `f99770a327f1b6ad3f79d0895c3dd9912b5f4a832fbdca8e13a1f728ed40adf9` |

The c8 and c12 plan objects are identical after removing the top-level `target_concurrency` field. The only plan delta is `8` to `12`; the experiment name, exact 30 challenge-order task IDs, argv array, settings SHA-256 `9a6feb908d976796b64d220c404222d0c64ead73082c1f96ecdb92c44e36bf45`, model/protocol, and label-free inputs are byte-identical. `load_plan` plus `build_jobs` validates 30 unique whole-task jobs and 50 queries. No argv contains an orchestrator-managed flag, panel flag, solution/checkpoint path, external URL, or non-isolated network setting.

The planned c12 root is `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre32k_compat_xhigh_c12_20260827`. The planned local dashboard is `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-full30-pre32k-compat-xhigh-c12-20260827.html`; its JSON neighbor uses the same basename. Neither path may be reused for a different command.

## Immutable remote preflight

Before arming the c12 supervisor, recompute these exact hashes on GH200B:

| Remote artifact | Required SHA-256 |
| --- | --- |
| `scripts/run_nvarc_opencode_fallback.py` | `1a63400c7360aa3deefc9b0b918284ef2bd031acc4a06aa36a36fa8beb731ab1` |
| `scripts/eval_opencode_precommit_reconcile_arc2.py` | `79c9e43a4de5a0d63b95f488568137c47c0dc29677b5939c87cb12d569c0b354` |
| `scripts/orchestrate_opencode_experiment_queue.py` | `82edc2b09863ebc14433f3eebc1b0f289b1fbd5a5025f5bf82f127f6785dcec4` |
| `scripts/run_opencode_plans_sequentially.py` | `6db83f7e19ab1834d8a28185839add733c71f4bcb6462eafed3af7afa531087b` |
| `src/modules/opencode_arc_runner.py` | `ea8c2ce2e0eca73f911319f0b0da5bdfe15947f33668f2fcc70a30668f7a4f95` |
| `src/modules/arc_tools.py` | `59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3` |
| `scripts/arc_eval_parse.py` | `95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0` |
| holdout30 challenges | `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c` |
| `eval_out/arc_holdout30_opencode_nvfp4_full30_c8_empty_20260827.json` | `50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e` |

The empty NVARC object must remain 30 tasks / 50 query rows / 100 `[[0]]` placeholder slots. The c12 plan deliberately points to this same immutable empty file; the filename's `c8` token is historical provenance, not a concurrency input. Run `py_compile` on all Python sources above. Verify `/home/ubuntu/.opencode/bin/opencode`, `/usr/bin/bwrap`, and the existing `qwen38-nvfp4` endpoint at `127.0.0.1:8000`; do not restart vLLM.

## Safe GH200B supervisor replacement while rolling is live

The replacement is permitted only while all of the following are simultaneously true:

1. Rolling orchestrator PID `472496` still has `/proc/472496/stat` starttime `504436119` and its command contains `orchestrate_opencode_experiment_queue.py` for the mirror-B rolling root.
2. The old supervisor state `/home/ubuntu/arc2026/eval_out/overnight_full30_c8_supervisor_B_32first_20260827.json` still has both arms `pending`, no `active_run_index`, and no c8/c12 full30 orchestrator state, PID, aggregate, or child process exists.
3. The old unit `arc-gh200b-overnight-full30-c8-32first-20260827.service` is merely waiting for the exact rolling PID/starttime. vLLM and rolling health are unchanged.

If any full30 handoff has begun, **abort the replacement**. Never stop a launched full30 merely to change concurrency.

With those gates true, copy the frozen c12 plan to `/home/ubuntu/arc2026/eval_out/overnight_full30_onefactor_plans/full30_c12_pre32k_launch_plan_20260827.json`, copy its dashboard settings to the same directory, and verify the hashes above. Then:

1. Stop only `arc-gh200b-overnight-full30-c8-32first-20260827.service`. Do not signal PID `472496`, any OpenCode worker, or vLLM.
2. Immediately recheck the exact rolling PID/starttime, both old runs still pending, absence of every full30 root/process, and the c12 plan/source/input hashes. If the rolling PID exited during this interval, fail closed and do not start either supervisor until the idle/full30 state is audited.
3. Use a **new state path and new unit name**. Reusing the old state correctly fails because the hardened supervisor treats the c12 plan as a plan-identity change.
4. Arm c12 pre32K first, followed by the already frozen c8 pre24K arm, with this exact command:

```bash
systemd-run --user \
  --unit=arc-gh200b-overnight-full30-c12-32first-20260827.service \
  --property=Restart=on-failure \
  --property=RestartSec=15s \
  --property=TimeoutStopSec=45s \
  --property=KillMode=control-group \
  /usr/bin/python3 -u /home/ubuntu/arc2026/scripts/run_opencode_plans_sequentially.py \
  --cwd /home/ubuntu/arc2026 \
  --state /home/ubuntu/arc2026/eval_out/overnight_full30_c12_supervisor_B_32first_20260827.json \
  --wait-pid 472496 \
  --wait-starttime 504436119 \
  --poll-seconds 15 \
  --idle-stable-seconds 15 \
  --run /home/ubuntu/arc2026/eval_out/overnight_full30_onefactor_plans/full30_c12_pre32k_launch_plan_20260827.json /home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre32k_compat_xhigh_c12_20260827 \
  --run /home/ubuntu/arc2026/eval_out/overnight_full30_c8_plans/full30_c8_pre24k_launch_plan_20260827.json /home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre24k_compat_xhigh_c8_20260827
```

5. Verify the new state contains the exact two plan/root identities, both statuses `pending`, `restart_count=0`, and `waiting_for` PID/starttime above. Verify the rolling PID and all its children are unchanged, vLLM is healthy, and the old unit is inactive. On a supervisor restart, the existing fail-closed state logic must preserve completed arms and accept only the identical plan hashes.

This procedure has a narrow race between stopping the old waiter and arming the new one. The exact PID/starttime recheck plus absence-of-root/process gate converts that race into a safe abort; it must never be handled by killing or overwriting an unexpectedly launched arm.

## Launch, dashboard, and stop contract

After the rolling PID exits naturally and the 15-second idle gate passes, the c12 queue should start with 12 running jobs, 18 pending, zero complete/failed, and vLLM waiting near zero. The dashboard must bind only to the c12 root's aggregate records/submission, orchestrator state/PID, per-task scratch trees, and frozen c12 settings. It must display all 30 tasks / 50 queries, label-safe official task-macro score, strict no-test-execution lower bound, task/query errors, task timing, vLLM state, and sandbox/inspection audits. Use the same completed c8 holdout30 reference dashboard as the frozen c8 contract.

The preregistered score gate remains unchanged: only after at least eight matched completed tasks, reference points at least 2.0, and historical ease at least 0.8, recommend a scoped queue stop if both official top-1 and top-2 ratios are strictly below 0.5. Long but active work inside the 14,400-second stage bound is not a health failure. Any stop is limited to the c12 orchestrator and descendants; preserve vLLM and completed artifacts.

Natural terminal requires 30 terminal jobs, 50 query records, independent official/strict rescoring, full task-time/error accounting, and a clean sandbox audit. The comparison is c8 versus c12 on identical data/protocol; cross-host stochasticity remains a caveat even though concurrency is the only configured factor.
