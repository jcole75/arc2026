# Qwen3.8 counterexample-reveal executable induction

## Question

Can a counterexample-guided reveal policy preserve or improve ARC-AGI-2
OpenCode coverage while reducing prompt and reasoning tokens enough to increase
the number of tasks completed in the Kaggle time limit?

## Label-safe protocol

For each task, the solver initially receives:

- one deterministic training input/output pair;
- every test input, but no test output;
- the executable `transform(grid)` contract.

The preferred successive-prediction arm also receives the input board of the
next training pair, but not its output. It must predict that output and emit or
revise one candidate program. A host-only verifier then evaluates the program
against every training pair. The verifier never returns hidden test
information. If the candidate passes every training pair, the task stops
immediately and the host runs the program on the test inputs. Otherwise, the
controller reveals the true output for that next training input, advances to
the next input in the frozen order, and resumes the same solver conversation.
The model never receives an unrevealed output through files, tool output, logs,
or the sandbox.

Retain counterexample selection as a separately reported challenger: after a
failed private verification, reveal the first hidden pair that the candidate
actually failed. It may need fewer rounds, but it is not the same treatment as
successive prediction and must not be mixed into its score.

The pair order is frozen before evaluation. Prefer the pair with the smallest
visible serialized size first, then advance in that same stable order. The
counterexample challenger reveals the first failing hidden pair in this order.
Both policies use only training data.

## Paired gate

Use a fixed eight-task panel selected without test labels and compare:

1. full-context OpenCode control;
2. counterexample reveal with the same model, reasoning level, output cap,
   executable verifier, task order, and wall-time ceiling.
3. successive prediction/reveal with those same settings, if the extra arm fits
   the bounded GPU budget.

Record per task:

- official top-1/top-2 points, exact solve, and query hits;
- total prompt, reasoning, and output tokens;
- wall time and model-server seconds;
- number and identity of training pairs revealed;
- next-pair prediction exactness before each reveal;
- candidate count and first all-training-pass time;
- whether the final program passed all training pairs;
- infrastructure/protocol errors.

Primary comparison is official points per GPU-hour. Promotion also requires no
loss in total official points on the paired panel and a clean sandbox audit.

## Successive-reveal result

The first bounded implementation is terminal and rejected. On tasks
`4c416de3`, `581f7754`, `62593bfd`, and `7666fa5d` with K=2, the full-context
and successive arms both scored `0.0/4` official top-1/top-2, zero exact tasks,
and `0/6` query hits. The successive arm used 84,419 output tokens and 582.13
aggregate request seconds, versus 13,305 and 109.00 for full context. It made
zero correct probe predictions in 12 attempts and achieved no early stops.
The independently sealed audit therefore has `approved=false`. This result
rejects the current successive prompt/controller, not every possible model
trained specifically for incremental induction; do not broaden the unchanged
mechanism or mix it into the separately defined counterexample-selected lane.

### Stateful-continuation result

The v1 runner did **not** implement the conversational state described above.
Each reveal round was a fresh chat-completions request containing the currently
revealed pairs, so the model did not see its preceding prediction, explanation,
or program.  The sealed v1 result therefore rejects stateless successive
re-prompting, but it does not test the stronger protocol:

1. show training pair 0 and input 1;
2. retain the assistant's predicted output 1 and complete candidate program in
   the conversation;
3. privately verify that program across all training pairs and stop immediately
   on an all-training pass;
4. otherwise append only the true output 1 and input 2, then ask the assistant
   to revise the same hypothesis and program;
5. repeat in the frozen order without revealing hidden test outputs or verifier
   details about any still-unrevealed training pair.

The separately hashed v2 runner tested that stronger stateful/delta protocol on
tasks `2d0172a1`, `7b0280bc`, `8f215267`, and `78332cb0` with K=1.  The
full-context and stateful arms both scored `0.0/4` official top-1/top-2, zero
exact tasks, and `0/6` query hits.  Stateful continuation made 13 requests,
generated 60,230 output tokens, and consumed 436.05 aggregate request seconds;
full context made four requests, generated 5,925 output tokens, and consumed
46.28 seconds.  The stateful arm predicted `0/6` next-pair outputs and achieved
zero early stops.  The immutable archive is
`/media/jcole75/8T/arc2026-runs/qwen38_stateful_successive_reveal_dev4_k1_gh200b_20260901_retry1`;
its `summary.json` SHA256 is
`7458470227a67d651685c7f1c92feff3e831864a43873650b0bd3f5984de005b`.

This rejects stateful successive reveal for the current Qwen3.8 policy: the
smaller first prompt did not compensate for repeated long revisions.  Retain
training-only all-demonstration verification as an ordinary early-stop gate,
but do not place either successive-reveal protocol in the Kaggle notebook.

On the frozen holdout30 challenge file, tasks have a median of three training
pairs (mean 3.13; range 2--6). Showing only the smallest first pair removes a
weighted 70.3% of serialized training-pair payload from the initial request;
all 30 tasks save at least 50%. This is prompt-payload evidence only, not a
runtime or quality claim, because fixed instructions and generated reasoning
can dominate total tokens.

## Routing use

The reveal trajectory is a dynamic label-safe router feature. A program that
passes all training pairs after one reveal can be accepted early. Repeated
counterexamples, unchanged code, or failure after the reveal cap routes the task
to the normal full-context xhigh solver. Static task features remain useful for
admission order, but they must not override this stronger online evidence.

## Cheap-first low-reasoning admission result

The bounded low-reasoning prepass also failed its configuration admission gate
before a matched four-task policy run was justified. The first `16K/8K`,
two-step, four-task attempt filled the 8K output cap before any tool call and
left all four `solver.py` files as the original 212-byte stub. Its xhigh
fallbacks were stopped because they would only duplicate the existing control.

A one-task `32K/16K`, four-step smoke on historically solved task `8f215267`
reached three read calls but still made no edit. The preregistered six-step
retry was the final configuration probe. It consumed `242.153` task seconds,
`37,452` output tokens and `119,752` total tokens; it issued two shell tools to
inspect the workspace and print the two revealed training pairs, but again
left the solver at frozen-stub SHA256
`aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`.
The same task's matched full-context xhigh control solved it in `500.464`
seconds with `56,807` output tokens. Thus the low prepass spent 48.4% of the
successful control's time without producing a candidate that could enter the
host training verifier.

The six-step smoke's independent protocol/scoring audit passed, but the
separate solver-edit admission gate failed. Its immutable diagnostic archive
is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_cheap_first_low32k_smoke1_retry2_gh200b_20260901.diagnostic-no-edit`;
summary SHA256 is
`63180b08ece85f30d4c9090883b508347667bdb7da5a874ef06e6c5fae36066c`
and manifest SHA256 is
`5904f9b6625da682069d9cf2abbf2229adb951b92b947c2005beb12a0e083c59`.
Do not spend a matched four-task arm on this low-reasoning prompt/controller.
Future work requires a policy trained to act tool-first, not merely more reveal
rounds or a larger low-reasoning token cap.

## Implementation constraints

- Do not place the complete challenge JSON or unrevealed training pairs in the
  model-visible workspace.
- Keep the complete training task only in the host controller/verifier.
- Continue the same solver state across reveals; do not pay for independent
  restarts unless measuring that as a separate arm.
- Checkpoint the submission after every completed task.
- Do not add this protocol to the September 1 submission unless the paired gate
  finishes before notebook freeze and meets the promotion criteria.
