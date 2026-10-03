# Should all training boards be included in the initial prompt?

**History correction, September 24:** the cancelled September 19 pair was not
the only prior relevant experiment. Actual September 7–8 initial HTTP messages
contain complete inline training pairs, and September 1 native sessions preserve
progressive revelation. See the [expanded audit](arc2_training_pair_history_audit_20260924.md).
The older switch to external context bundled multiple policy changes and did
not establish that removing inline boards itself improved score-throughput.

The user asked whether the current presentation is appropriate; this is not
an instruction to switch prompts. No prompt change was deployed during this
audit. Keep the SWE system prompt: the September 15 matched test scored 9/49
with its original control versus 7/49 with the proposed replacement.

## Evidence

- R48 includes every test input once, but externalizes the training input/output
  pairs in RLM tools. Its empty `Training examples` heading is misleading.
- The September 19 inline-training pair has no usable result. Both runs have
  `CANCELLED.json` receipts: they were cancelled to prioritize the corrected
  full-public task-cap comparison after the v3 infrastructure failure. The
  treatment did not establish a win or a loss.
- Across the 30 completed R48 base **main stages**, there were 39 workspace
  discovery calls, 96 setup-file reads, 18 raw `arc_data.json` reads, and 92
  other tool calls. Seventeen tasks read the raw fixture. The median number
  of setup/discovery calls was four. Some of these reads, especially reading
  solver.py before editing, remain useful even with inline boards; do not
  describe all 135 setup/discovery calls as removable overhead.
- All 30 main stages stopped at the six-unmodified-turn guard. Their median
  duration was 588.4 seconds. This does not prove the duration was caused by
  reading, or that inline boards would solve these tasks.

## Measured prompt cost

All 30 first model requests were matched to the current task by their compact
test-input board. Using the live model's `/tokenize` endpoint, the counterfactual
replaced the empty training section with every compact training pair and
clarified that the same pairs remain available in the REPL. The SWE system
prompt, tools, test inputs, formatting, and chat-template request were retained.
This was CPU tokenization only: no generation, optimizer update, scoring
feedback, current-run mutation, or query labels were introduced.

| Initial request | Tokens |
|---|---:|
| Actual external-training prompt, median | 8,407 |
| Complete training pairs inline, median | 10,065 |
| Per-task added tokens, median | 1,589 |
| Per-task added tokens, range | 734–3,777 |
| Largest complete inline request | 12,549 |
| Harness context capacity | 65,536 |

These are initial prompt tokens, not generated tokens or a measurement of
runtime savings. Extra prefix text is carried into later turns, while the
external policy also adds training data through tool outputs. Total trajectory
cost and accuracy require an actual matched comparison.

## Recommendation

The evidence favors testing complete compact training pairs inline while
retaining RLM tools for targeted computations. The measured initial context
cost is modest relative to capacity, and the current policy spends calls
retrieving data the agent necessarily needs. However, neither the prior trial
nor these token counts establish an accuracy or solves/hour gain. A controlled
comparison should change only training-board presentation, with the same SWE
prompt, model, panel, rescue policy, deadline and concurrency. Judge exact
outputs/hour, time to first solver write, discovery calls and total tokens.

The independently identified rescue-budget repair remains prepared as R49;
it must not be silently combined with a prompt change and described as a
prompt-only test. Current R48 remains unchanged.

Token receipts: [TOKEN_COST.json](arc2_prompt_presentation_audit_20260923/TOKEN_COST.json).
