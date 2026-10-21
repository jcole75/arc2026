# ARC 2 turn based reasoning workbench

Design date: October 20, 2026. Status: **earlier program-workbench baseline**.
Following the user's clarification, the active implementation is the
[direct board game](arc2_board_game_20261020.md). This document describes the
earlier program-based experiment.
The local Qwen3.8-27B GGUF adapter is connected. Flash-Next and production
L4 quality/throughput remain unmeasured.

The user's next requested panel is the first 15 of holdout 30. Its fixed
concurrency sweep and matched full solver runs are recorded in the
[holdout 15 concurrency experiment](../experiments/arc2_turn_holdout15_concurrency_20261020.md).

The user subsequently authorized fresh GPT-6 Luna agents at max effort as
stand-ins. A separate external-actor bridge now tests the same persistent state
and training verifier without pretending that unreported agent tokens satisfy
the native hard cap. See [the external actor workflow](../guides/arc2_external_actor_workflow.md).

The [local 3090 development screen](../experiments/arc2_turn_workbench_3090_20261020.md)
produced one exact query solve on two official-training development tasks with
4K turns. The paired control comparison was incomplete. Action formatting and
truncation were substantial failure sources; the runner now uses a nonempty,
argument-checked JSON schema, verified by a live canary. A clean quality and
throughput comparison with that final interface remains necessary.

Give the model a persistent transformation workspace and a small number of
bounded turns. Each turn observes the current candidate and evidence, chooses
a batch of actions, and receives training-only transition receipts. Preserve
programs, intermediate boards, hypotheses, and failed experiments outside the
model context. The next turn continues the same investigation without replaying
the complete reasoning stream.

The desired improvement is **held-out solves per GPU-hour**, with less active
context per request. A 16K turn limit alone does not guarantee either faster
solving or fewer total generated tokens.

## The game for ARC 2

In this earlier experiment, the evolving state was a reusable transformation
program and its scratch boards. An action edited or executed that program
across demonstrations. The user's clarified design instead builds query boards
directly with editor tools; it does not require a final executable program.

```mermaid
flowchart LR
    E[Demonstrations and current workspace] --> M[Bounded model turn]
    M --> A[Batch of typed actions]
    A --> X[Execute on training inputs]
    X --> R[Transition receipts and counterexamples]
    R --> S[Save programs branches and evidence]
    S --> E
    S --> F[Freeze candidates]
    F --> H[Host executes test inputs after generation stops]
```

All demonstrations should be available from the first turn. ARC-3 contributes
the observe/act/remember architecture; ARC-2 feedback comes from supplied
demonstrations. The system has no oracle for an unknown test output and no
ability to request new ground-truth examples. The official ARC guidance also
requires keeping evaluation labels out of algorithm development and selection:
[ARC-AGI-2 repository](https://github.com/arcprize/ARC-AGI-2/blob/main/readme.md).

## State and memory

| Stored state | Purpose | Included in the next model request |
| --- | --- | --- |
| Original demonstration grids | Immutable evidence; each verifier starts here | Complete grids in a stable prefix |
| Test input grids | Structural reasoning only | Prompt only; never execution feedback |
| Current program and active branch | Continue useful work | Complete active program |
| Scratch boards and intermediate variables | Preserve partial computation | Selected boards or recomputable summaries |
| Small candidate portfolio | Preserve alternative rule families and rollback | Branch identities and training status; retrieve code when selected |
| Hypothesis ledger | Record rule, assumptions, evidence, and rejected alternatives | Bounded factual entries; model claims remain distinct from verifier results |
| Training verifier receipts | Shape, exact pairs, changed cells, errors, bounded differences | Latest counterexamples and action consequences |
| Full requests, responses, reasoning, usage, transitions | Replay, debugging, provenance, later task-disjoint policy training | Archive only; no automatic reasoning replay |

Host-computed facts and model hypotheses must have different provenance. A
summary cannot turn a model assertion into verified evidence. In the prototype,
the ledger is explicitly model-authored; only the separate verifier reports
establish a training pass.

Memory is persistent task state, not model weight adaptation. Across different
tasks, begin with an empty task ledger. Later, reusable operator documentation
or task-disjoint training examples can be added as separately evaluated changes.
Do not retrieve a prior solution by task identifier or search scored traces.

## Actions and batching

The production interface should expose a small set of actions:

- **Inspect** demonstrations, connected objects, color roles, bounding boxes,
  containment, symmetry, and relational differences. Return bounded data.
- **Remember** a hypothesis, supporting training indices, rejected alternative,
  or unresolved distinction. Keep this short and evidence-linked.
- **Edit program** by replacing a function or changing a typed operation.
- **Run** the shared program or an intermediate stage on training examples.
- **Fork, select, and restore** candidates without losing an earlier training pass.
- **Compare** candidate predictions and the demonstrations that distinguish rules.
- **Finish** with a frozen primary candidate and, if justified, a coherent second.

Use parameterized macro actions such as extract objects, select a component,
align, move, reflect, recolor, crop, fill, or compose. General Python
`transform(grid)` remains necessary as an escape hatch for rules outside the
operator vocabulary. It should use the existing isolated, training-only ARCsmith
verifier, with a persistent branch namespace or serialized variables. Reuse
`scripts/eval_opencode_precommit_reconcile_arc2.py` and
`src/modules/opencode_arc_runner.py` for that integration; resource limits alone
are not filesystem/network isolation.

Batch up to eight deterministic actions. A known composition can run without
another model call. An uncertain outcome should end a batch, allowing the next
turn to use the receipt. Validate schemas and limits before execution; a failed
batch must not leave half-applied program edits. Charge the generation even if
its JSON, actions, or candidate are invalid.

Every candidate evaluation restarts from immutable original training inputs.
Intermediate boards remain scratch state. Allow multi-step programs whose
intermediate pixel match becomes worse; pixel accuracy is diagnostic, not a
monotonic reward. Prefer whole-pair consistency and coherent, simple rules.

## Concrete example

Suppose every demonstration shows an object padded by background, then a tight
crop with one payload color changed while orientation is preserved.

1. Turn one records two alternatives: crop-and-reflect, or crop-and-recolor.
   It tries crop-and-reflect across every demonstration. Receipts expose the
   orientation and palette mismatch.
2. Turn two records why reflection fails, saves that branch, and batches crop,
   recolor, and full-training verification on a new branch. Intermediate boards
   and the executable composition persist.
3. After considering ambiguity, a finish action freezes the shared program.
   Generation stops; the host applies it to the query inputs without returning
   test feedback to the model.

The next turn needs the candidate, discriminating evidence, and failed-rule
record. It does not need the complete earlier monologue. The CPU demonstration
implements this example and reloads its journal between every turn.

## Thinking and context budgets

Interpret 16K conservatively as **at most 16,384 newly generated tokens per
logical turn, including reasoning and the action payload**. This is stricter
than allowing 16K thought plus an uncounted final answer. Keep per-turn,
per-task, and context budgets separate.

| Budget | Initial production screen |
| --- | --- |
| Generated tokens per turn | Hard ceiling 16,384 |
| Reasoning versus actions | Proposed 12,288 reasoning + 4,096 action reserve |
| Turns per task | At most four; stop earlier when accepted or stalled |
| Total generated tokens per task | At most 65,536 across turns, retries, and forced-answer continuations |
| Input prompt | Target at most 12,288 tokens with the exact deployed tokenizer/template |
| Model context | 32,768 accommodates the proposed prompt plus generation |
| Action batch | At most eight actions |

Start with the existing successful thinking mode and cap its duration; the repo
lists low reasoning effort as a closed direction. Reducing effort and limiting
the length of a high-effort turn are separate interventions. Subsequently test
8K turns if the 16K system first preserves useful candidate delivery.

For a compatible server, request a tested reasoning-token limit and an
independent total-generation limit. Do not assume that an OpenAI-compatible
endpoint implements or honors `thinking_token_budget`: the installed version,
parser, template, and both model families need a canary. Current vLLM documents
the field ([sampling parameters](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)).

If native reasoning limits are unavailable, the alternative is a two-stage
logical turn: generate at most 12,288 tokens, then, only when necessary,
explicitly close thinking and reserve at most 4,096 for the action. Sum both
requests' generated tokens against the same turn and task budgets. The Qwen
documentation describes this continuation pattern, but exact closure tokens
must be checked for the deployed models:
[Qwen thinking budget](https://qwen.readthedocs.io/en/v3.0/getting_started/thinking_budget.html).
Count additional prompt/prefill work and latency as well; it is not free.

A plain `max_tokens=16384` limits total generation but does **not** reserve space
for a valid action. If the model stops inside thinking or emits truncated JSON,
archive it, charge the tokens, and execute nothing. An automatic repair or
forced-answer call must consume the existing task budget. No hidden retries.

Limit active context independently. Rebuild each request from the fixed task
prefix, current program, small ledger, and recent receipts; archive old reasoning.
Release completed generation requests so their histories do not remain active
KV sequences. Prefix caches can retain reclaimable old blocks, so measure real
KV residency, preemptions, prefill cost, and sustainable concurrency. A 16K
generation limit does not itself imply a 16K context or a fourfold speedup.

If mandatory task evidence cannot fit the configured prompt budget, route the
task to an explicitly larger-context lane or record it as unsupported. Do not
silently drop demonstrations, change the panel, or label it a model failure.

## Stop and selection policy

Require a provisional executable candidate early. After the first full training
pass, audit assumptions and the nearest competing rule instead of spending the
remaining budget indiscriminately. Preserve a distinct second rule when the
demonstrations leave genuine ambiguity. Never manufacture a second attempt by
perturbing output cells.

Keep the first passing candidate safe while exploring another branch. Stop on
the fixed token/time limit, repeated identical candidate hashes and outcomes,
or repeated investigation with no new discriminating evidence. A production
controller needs these stagnation fuses in addition to the prototype's hard
turn/token/action limits. Do not re-open a rejected rule without new evidence.

Freeze candidate identities and selection before host-side query execution.
Host scoring is separate and cannot feed another turn or change which program
is selected. A full training pass is reported as a training pass, not a held-out
solve. Keep any existing NVARC integration and slot-selection policy frozen
during the first experiment; adding the workbench to the ensemble is a later gate.

## Existing evidence and integration

This is related to earlier repo experiments, with important unresolved risks:

- `standalone/lean_arcsmith/lean_solver.py` already implements code proposals,
  training feedback, short repairs, and forced-answer salvage. Reuse its client
  ideas, but keep query execution after candidate selection and use the stronger
  isolated verifier when supporting generated Python.
- `docs/experiments/arc2_training_pair_history_audit_20260924.md` reports that
  stateful successive reveal used 60,230 output tokens and 436.05 summed request
  seconds versus 5,925 and 46.28 for its control; both were 0/6 query outputs.
  An external-context RLM comparison improved eventual accuracy but reduced
  task points/hour from 5.14 to 3.44. These are small/different-policy results;
  persistence and external memory have not by themselves established a speed win.
- `docs/experiments/qwen38_counterexample_reveal_protocol_20260901.md` rejects
  the tested successive-reveal policies. Keep all demonstrations available in
  the new baseline; withholding/revealing them is not required for this design.
- ARC-3's atomic run state, action receipts, exact context accounting, and
  failed-test ledgers provide useful engineering patterns. Relevant source is
  under `/home/jcole75/Documents/ChatGPT/arc3 late season 2026/src/arc3qwen/`
  and `/home/jcole75/Documents/ChatGPT/arc3 2026 harness/arc3_harness/state.py`.

The difference to test is a bounded active context with persistent executable
state and batched, evidence-producing actions. Repeatedly asking for another
short answer, growing a normal chat history, or merely hiding boards in files
would not establish that mechanism.

## Prototype and acceptance checks

`standalone/arc2_workbench/workbench.py` provides:

- A typed grid interpreter with crop, recolor, flip, rotation, transpose, and
  tiling; branch, ledger, verification, and freeze actions.
- Training-only receipts after each action and atomic batches.
- A single-writer journal with a hash chain and atomic durable writes; semantic
  state resumes without regeneration. Interrupted requests retain their full
  token reservation; invalid responses cannot obtain free retries.
- A model adapter boundary with a hard request cap, cumulative usage accounting,
  exact-token-counter callback, prompt overflow refusal, and reasoning excluded
  from subsequent context. The local llama.cpp adapter uses the deployed
  `/apply-template` and `/tokenize` endpoints and reserves action tokens with
  `reasoning_budget_tokens`. The initial live canary matched 72 prompt tokens
  exactly and reported 42 total generated tokens in both usage and timing data.
  The default smoke runner uses `LlamaCppJson` with an explicit, nonempty schema
  for every action's arguments. Generic `json_object` was ignored by the local
  chat implementation; a schema that constrained only `op` still allowed invalid
  arguments. The final live canary prevented an extra `scope` argument.
- An opt-in general Python action in a read-only Bubblewrap namespace. Candidate
  processes receive source and training inputs only, with no repository, home,
  expected outputs, query inputs, or network. Standard library only; CPU, memory,
  output-file size, process count, and wall time are bounded. Host code produces
  training feedback and rejects input mutations.
- A synthetic demonstration with process-independent reloads between turns and
  focused tests for persistence, rollback, rejection, budget limits, interruption,
  training feedback, and prompt-only query handling.

The journal is an immutable logical event sequence saved by atomic replacement,
not a physically append-only file. Rewriting it is appropriate for this small
prototype; use append-only events plus atomic snapshots for larger research runs.
The writer lock lasts for the Workbench object's lifetime.

The prototype does **not** yet provide persistent arbitrary variables,
connected-object tools, competition submission generation, a replay UI,
stagnation fuses, or a production scheduler. Its six built-in operators remain
a mechanism fixture; the live development screen enables general Python for
both arms. The `--demo` command uses scripted responses and synthetic token
counts. Its training passes do not establish model performance or speed savings.

```bash
python3 -m standalone.arc2_workbench.workbench --demo --output /path/to/new/run
.venv/bin/python -m pytest -q tests/test_arc2_workbench.py tests/test_arc2_workbench_runtime.py
```

Local validation on October 20: **27 focused tests passed**, Ruff checks passed,
and the scripted CPU demonstration progressed from 0/2 exact training pairs to
2/2, then froze the corrected pipeline. The journal reloaded between every
turn. This verifies the environment/controller mechanics; no model was called
and no test inputs were executed.

## Bounded experiment after integration

The local HTTP/tokenizer adapter and isolated general Python action are now
implemented. The user authorized local 3090 tests. Begin with reasoning closure,
action delivery, usage receipts, and training-only execution on a synthetic
fixture, then run a small official-training development panel. Repeat the
serving canaries for Flash-Next before using that model. Keep CPU mechanism
checks independent of model downloads or GPU launches.

The first local smoke compares one 16K call with up to four 4K calls, each with
the same 16K total-generation ceiling and the same Python action/verifier.
Tasks are selected by hashing official-training task IDs; query solutions are
opened by the host only after every arm's generation and selection are frozen.
The host stops at the first active full training pass in both arms. This screens
the mechanics and small-turn loss; it is smaller than the proposed main study
below and does not establish held-out evaluation performance.

Then preregister a label-blind, task-disjoint development panel of 12 tasks,
shared model snapshots, task order, seeds, hardware, total generation allowance,
and wall-time ceiling. Use the generalized executable interface rather than
the six-operator fixture. Compare three primary arms:

1. Current 64K direct solver, measuring practical baseline solves/hour.
2. One-shot 64K executable induction with the same verifier and helpers.
3. Persistent four-turn solver, at most 16K per turn and 64K per task, with those
   same helpers. Preserve ledger and candidates, batch known actions.

This separates changing the answer representation from changing the turn loop.
On development only, add a one-shot 16K arm and a same-turn-budget full-history
arm if needed to understand short-budget loss and the value of compact memory.
Keep exploratory variants out of the untouched confirmation panel.

Report exact/top-2 task points, exact query grids, total task points/GPU-hour,
wall time, model generation tokens, prompt/prefill tokens, first candidate time,
first full training pass, truncated/no-action requests, novel versus repeated
candidates, turn counts, sandbox failures, and peak KV/preemptions. Count all
failed requests and startup overhead; report warm-server timing separately.

Stop after the first small mechanism screen if the model mostly burns 16K
without actions, repeats disproven rules, cannot retain state, or loses solves
without enough throughput gain. An initial development promotion target is
at least 15% more held-out task points/GPU-hour with no lower total task points
under the same wall-time cap, followed by an untouched confirmation panel and
actual L4 timing. Small panels are screening evidence, not a reliable estimate
of a small percentage improvement. Do not deploy based on training fit or
improved generation throughput alone.
