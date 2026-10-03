# R57: training boards in the initial prompt

The user authorized prompt selection by exact solves per fully charged hour,
followed by optional second-answer evaluation and then fresh, correctly served
RL. R57 completed successfully: inline6/50 versus reused external9/50 in about
one charged hour each. See `arc2_prompt_boards_r57_result_20260924.md`.
It was evaluation only, not a training update.

## Frozen comparison

- Root: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_prompt_boards_r57_20260924`.
- User service: `arc2-prompt-boards-r57-20260924.service`.
- Controller: `scripts/run_arc2_prompt_comparison_20260924.py`.
- Bundle manifest SHA256: `0adbdc66dbdc50539ac6cf0ff4e1c0bd10a69c7698856b59f919aede20323959`.
- Evaluator SHA256: `b57c9407ac68f6c5118eb905ab6d833e8843fec5850df036bd4a6332cdc44d57`.
- One new inline-board arm; R56's independently accepted **unmodified base**
  arm is the explicitly reused external-board control: 9/50 in 3581.887746s,
  9.04551 correct outputs/hour. This is not an independent replication.
- Existing holdout30, 30 official evaluation tasks/50 outputs; c15,
  multiple-test-first, seed2026092301, 3600s startup through cleanup.
- Same R56 LoRA-enabled serving configuration, export, vLLM image/parser/MTP/KV,
  sampling, original SWE, task instructions, tools, default compaction and
  thinking-enabled rescue. **All scored requests use `qwen38-nvfp4`; no adapter
  is applied to them.** The loaded export only matches the control's server.
- The new `--rlm-inline-training-boards-only` adds the complete compact training
  input/output grids. It adds none of the legacy inline flag's behavioral
  instructions. All query inputs still occur once. Workspace training fixtures
  and REPL tools remain available; query labels remain host-only.
- All requests pin the environment date to September24, matching R56's base.
  R56's failed paired date-equality check and its original evidence are unchanged.

`REFERENCE.json` pins the completed control artifacts and actual forwarded
requests. The CPU preflight checked all 30 initial task requests and the canary,
the native renderer, effective policy and server command. At runtime,
`PRESENTATION_INTEGRITY.json` removes exactly the declared board fragment and
requires the resulting user message to equal the reference HTTP message,
including OpenCode's quote escaping. System and tool hashes must also match.

The local implementation passed 89 integration/policy tests; four additional
tests executed the exact frozen evaluator and checked board-only rendering and
solver timeout behavior. Preparation checksum/import failures were repaired
before any GPU dispatch; the frozen running bundle is unchanged.

## Launch acceptance

The native canary wrote a real training-verified solver and passed 1/1 using
three completed requests. At the launch observation, the main panel had 48
request files, 29 completed captured requests and 58 parsed native tools; GPU
utilization was 100%. The first 15 task prompts passed exact board-only audit.
`LAUNCH_VERIFIED.json` contains the request, route and GPU evidence. The score
remains provisional until the controller finishes its checks.

The dashboard shows R57 as **Training boards: external vs in prompt**, with
the completed R56 base explicitly marked reused. Existing full traces remain
on disk and recent evaluations stay visible.

## Separately prepared optional second executable answer

`scripts/arc_second_answer.py` and the evaluator/scheduler integration are local
preparation, **not in R57** and not yet accepted on the GPU. They provide:

```text
--second-answer-phase
--second-answer-max-seconds 180
--second-answer-reserve-fraction 0.25
```

The default is off. `--no-second-answer-phase`, or maximum seconds zero, skips
it entirely; Kaggle can use that switch with the same runner. No notebook or
Kaggle run has been launched or promoted by this change.

When enabled, it reserves at most the configured fraction/cap inside the
existing finite task and global deadline. Short late-dispatch windows run only
the original phase and never round the remaining allowance up. Phase one uses
its own workspace and persists `FIRST_ANSWER.json` before phase two. Phase two
uses a separate workspace and sees only the previous solver source, the chosen
task presentation and training feedback, never host query predictions or labels.
The host may fill attempt2 only with a distinct, training-verified candidate from
a clean whole-task program. First-phase files and attempt1 are retained even if
the second phase fails. Infrastructure errors are explicit and rejected by the
evaluation acceptance audit. Nested second-phase records preserve its source,
protocol checks, stages and timing.

93 targeted phase/integration/dashboard tests passed after integration, including
two real evaluator calls with mocked generation, first-program preservation,
disabled/zero-cost skip paths, duplicate/unverified rejection, deadline clamping,
and failure evidence. Before promotion, freeze a NEW narrowly patched bundle,
pass a native two-phase canary with actual tool/request capture, then measure
top1, top2, incremental second-slot hits and total charged solves/hour on the
selected presentation. Do not merely enable the old direct-output guess flag.
Report per-phase written/verified coverage and skipped/failed phases explicitly.
If this becomes the RL policy, strict trajectory/sampling/reward replay must
cover **both** phase records; first-phase-only capture is not accepted.

## Authorized continuation

At 03:56 UTC, R58 was queued behind successful R57 completion. It will select
the measured board presentation, pass a real two-phase native gate, and only
then admit the separate optional-answer ablation. See
`arc2_second_answer_r58_20260924.md` for the immutable bundle, CPU tests and
queue receipt. It has not yet made GPU requests; R57 remains unchanged.

The monitor now runs every ten minutes. Prepare the next bounded experiment
while the GPU works, then dispatch promptly after accepted completion and an
ownership check. Use the measured solves/hour winner; a close/noisy result may
justify a bounded replication, not endless prompt searching. Next is the
separate second-answer ablation. Then start a pristine RL pilot, prove one real
full65K update changes the model used for the following rollout, run at most
eight updates, and perform fresh matched base/trained holdout30 evaluation.
Do not resume R29's invalid training or run work merely to show utilization.
