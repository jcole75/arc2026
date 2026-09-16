# Staged ARC knowledge and search: decision note

Date: 2026-09-15

## Current baseline and observed bottleneck

The current OpenCode/RLM reference asks one Qwen3.8-27B trajectory to write and
training-test a Python `transform(grid)`, with host verification and an optional
rescue/repair continuation. Its objective is official top-2 correct query
outputs per startup-through-cleanup charged hour on a 30-task continuous-
admission panel.

The generic Michael Hodel DSL availability treatment did not demonstrate a
library mechanism. In its completed tasks the model read the quickstart twice
but retained zero DSL imports. A later six-task index added 319 first-request
tokens and again produced zero retained DSL-using solvers. Therefore another
static API dump or stronger instruction to use the DSL is not the next useful
test.

## Primary empirical sources

Lei et al., [From Reasoning to Generalization: Knowledge-Augmented LLMs for ARC
Benchmark](https://arxiv.org/abs/2505.17482), report that repeated-sampling
planning-aided code generation was their strongest base solver and that
progressively adding three levels of knowledge priors improved it by about five
absolute points across their evaluated models. Their claimed mechanism is
staging: later priors are supplied after earlier attempts, reducing interference
from irrelevant knowledge.

Pourcel et al., [Self-Improving Language Models for Evolutionary Program
Synthesis](https://arxiv.org/abs/2507.14172), and the authors' [SOAR reference
implementation](https://github.com/flowersteam/SOAR) use large populations of
Python programs, execution feedback, refinement and hindsight learning. The
published system samples thousands of programs, so its reported ARC-AGI-1
accuracy is not a runtime-matched substitute for our single-GH200 OpenCode
policy. The transferable point is narrower: verified candidate diversity and
targeted refinement are distinct actions, and failed programs can still provide
training or refinement signal.

## Relevance and limits

These sources support testing targeted staged guidance or candidate diversity;
they do not establish that either improves Qwen3.8-27B on ARC-AGI-2 under a
one-hour, c15 budget. KAAR's additional stages and SOAR's large populations can
consume the entire competition budget. Neither source supplies a label-safe
task selector for our public30/confirmation30 protocol.

Our evidence says the current expensive rescue continuation can improve
correct-output throughput on at least one fresh seed, while a broad static DSL
prompt was ignored. That favors measuring what the rescue actually changes
before adding another knowledge interface.

## Smallest falsifiable next test

Do not queue a new GPU arm until the frozen three-seed rescue comparison seals.
On those existing trajectories, measure without new model calls:

1. distinct training-verified source hashes per task before rescue and after
   rescue;
2. whether rescue produces a genuinely different executable program or only
   rewrites/explains the existing candidate;
3. first training pass, last accepted commit and task release times;
4. correct-output gains, losses and censoring by rescue opportunity; and
5. extra captured tokens and charged seconds per new verified source.

If rescue gains are concentrated in tasks where it creates a new verified
program, prepare one isolated **diversity** treatment that asks the existing
rescue call for an alternative transformation unsupported by the first
candidate's assumptions. Keep prompts, tools, repair allowance, task order,
seed, c15 and budget fixed. If gains instead follow correction of explicit
training failures, test the already prepared compact procedural addendum or
source-bound verifier feedback, not a DSL library.

If neither mechanism is present, reject the extra rescue compute despite a
favorable aggregate score. A staged knowledge treatment becomes eligible only
after traces identify a repeated missing abstraction. Retrieve one short,
generic procedure from training-visible features, charge retrieval and prompt
tokens, and compare it against the same compact-guidance baseline. Require
recorded use in a retained solver plus a score-time gain; reads alone do not
count.

## Leakage and promotion rules

Retrieval may use training inputs/outputs, generated source, verifier results and
inference-visible timing. It may not use query outputs, host scores, task IDs as
semantic keys, prior held-out solutions or task-indexed solver programs. The
first test remains exposed development evidence. Promotion still requires the
goal's paired-seed gate, an exposure-audited confirmation30 and physical four-L4
validation.
