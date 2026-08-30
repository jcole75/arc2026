# Public NOOA ARC-2 adapter (not an AVO reproduction)

## Research question

Can the public NVIDIA NOOA framework be tested as a label-safe, whole-task
ARC-AGI-2 harness without confusing it with NVIDIA's unreleased AVO system?

## What NVIDIA's published ARC-AGI-3 result used

NVIDIA's August 21, 2026 technical post reports a **100.00 RHAE public-set**
result: 183/183 levels across 25 environments in 6,624 environment actions.
The reported system used:

- Claude Opus 5;
- exact 64x64 text-grid observations, without image tokens;
- the AVO long-horizon backend, including persistent memory, supervision,
  tools, and AVO's own execution loop;
- the official public-set scorecard, not the semi-private or private sets.

Primary source:
<https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/>

The linked AVO paper covers autonomous evolutionary GPU-kernel search; it does
not release the ARC-AGI-3 AVO harness:
<https://arxiv.org/abs/2603.24517>.

## What is actually public in the installed checkout

The checkout at `/media/jcole75/8T/arc2026-tools/labs-OO-Agents` contains a
different ARC-AGI-3 reference example:

- one NOOA agent, not the reported AVO backend and supervisor;
- NOOA memory or Markdown-file knowledge variants;
- a direct game IPC harness;
- current competition config `openai/openai/gpt-5.5`, `xhigh`;
- additive PNG plus text-grid observations;
- a 25-game, parallel-25 public competition configuration.

No AVO implementation or `Agentic Variation Operators` implementation is
present in that checkout. Generic documentation says users can implement
supervisors in NOOA, but that is not the unpublished AVO supervisor.

Therefore the adapter below is a **public NOOA framework experiment**. It must
not be presented as a reproduction or ablation of NVIDIA's 100% AVO result.

## ARC-2 adapter design

Files:

- `scripts/eval_nooa_arc2.py`: host orchestrator, sandbox, independent verifier,
  scoring, and dashboard-compatible record writer.
- `scripts/nooa_arc2_agent.py`: guest-only NOOA direct and CodeAct agents.
- `src/tests/test_eval_nooa_arc2.py`: focused protocol/security/dashboard tests.

Protocol:

1. One direct NOOA Predict pass sees all training pairs and all test inputs. It
   returns two coherent whole-task candidate sets. No tools are available.
2. The direct candidates are frozen host-side.
3. A fresh NOOA CodeAct process gets a disjoint whole-task workspace. It cannot
   see the direct candidates. It may read four allowlisted files, update only
   `solver.py`, and call a training-only verifier.
4. Both processes run in bubblewrap with a new network namespace. A Unix-socket
   bridge exposes only the declared local OpenAI-compatible model port.
5. Protected task/verifier fixtures are checked and restored after the model
   exits. A separate no-network bubblewrap process verifies training and applies
   the shared `transform(grid)` to every test input.
6. Holdout labels are opened only after both model processes and the independent
   verifier have exited. Attempt 1 prefers verified code; Attempt 2 uses the first
   distinct frozen direct candidate. If code fails, the two frozen guesses fill
   the two slots.

The NOOA checkout and Python runtime are read-only guest mounts. Dangerous
guest-runner imports are hidden from NOOA's generated-code namespace. The outer
OS sandbox, not NOOA's AST restrictions, is the containment boundary.

## Validation

CPU-only validation completed:

```text
6 passed in 0.26s
ruff: all checks passed
py_compile: passed
bubblewrap NOOA guest --help smoke: return code 0
```

The guest forces LiteLLM's bundled local model-cost map, preventing its default
startup fetch. The sandbox smoke had no stderr and no network warning.

No GPU/model evaluation was launched as part of this adapter task.

## Local 3090 handoff

First run one task with conservative limits (replace the port/model if the live
server advertises different values):

```bash
cd /home/jcole75/arc2026
.venv/bin/python scripts/eval_nooa_arc2.py \
  --base-url http://127.0.0.1:8085 \
  --port 8085 \
  --model-id qwen3.8-27b-ud-q4-k-xl \
  --task-id 16b78196 \
  --run-label nooa-whole-task-16b78196 \
  --output /media/jcole75/8T/arc2026-models/qwen38/eval/nooa_whole_task_16b78196.json \
  --output-tokens 12288 \
  --max-iterations 8 \
  --max-tool-calls 32 \
  --direct-timeout-s 900 \
  --code-timeout-s 1800
```

Render the permanent grouped dashboard:

```bash
.venv/bin/python scripts/watch_arc_taskgroup_dashboard.py \
  --host local \
  --records /media/jcole75/8T/arc2026-models/qwen38/eval/nooa_whole_task_16b78196.json \
  --final /media/jcole75/8T/arc2026-models/qwen38/eval/nooa_whole_task_16b78196.json \
  --task-ids 16b78196 \
  --output /home/jcole75/arc2026/dashboard/arc-results/nooa-whole-task-16b78196.html \
  --once
```

## Remaining blockers and interpretation limits

- The AVO ARC-AGI-3 backend, supervisor policy, memory schema, prompts, and
  context-management implementation are not in the public NOOA checkout.
- This adapter tests NOOA's Predict/CodeAct execution pattern. It does not test
  AVO's long-horizon evolutionary lineage or supervisor interventions.
- Local Qwen tool-calling and structured-output compatibility are not yet
  measured through NOOA. The first smoke should be treated as harness validation,
  not a score estimate.
- ARC-AGI-3 is interactive and rewards knowledge carried across levels. ARC-2 is
  a static induction task. Persistent cross-task memory would be both less
  analogous and a contamination risk, so this adapter intentionally excludes it.
