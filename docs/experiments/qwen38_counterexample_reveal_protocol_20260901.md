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

### Unresolved stateful-continuation variant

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

This stateful/delta variant needs a new, separately hashed runner and audit.  Its
first gate should be a tiny development panel with at least three training pairs
per task and a nonzero but imperfect full-context control, because the v1 hard4
panel's `0/4` control was not discriminative.  Compare official points, exact
tasks, query hits, prompt/output tokens, model-server seconds, probe accuracy,
and early stops.  Promotion still requires at least equal paired official score
and better official points per GPU-hour.  Prefix-cache reuse may reduce repeated
prefill work, but growing conversation history means this is an empirical speed
claim, not an assumed saving.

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

## Implementation constraints

- Do not place the complete challenge JSON or unrevealed training pairs in the
  model-visible workspace.
- Keep the complete training task only in the host controller/verifier.
- Continue the same solver state across reveals; do not pay for independent
  restarts unless measuring that as a separate arm.
- Checkpoint the submission after every completed task.
- Do not add this protocol to the September 1 submission unless the paired gate
  finishes before notebook freeze and meets the promotion criteria.
