# Four-L4 public120 c16 bounded diagnostic — terminal result

## Result

The private Kaggle diagnostic `jcole75/opencode-public2h-c16-bounded-20260919`
completed on four physical NVIDIA L4 GPUs. It was a visible-public evaluation
only; it did not create a competition submission or hidden rerun.

- Full startup-through-cleanup clock: **7,017.96 seconds (116.97 minutes)**.
- Model startup to competition start: **882.95 seconds (14.72 minutes)**.
- Inference phase: **6,037.58 seconds (100.63 minutes)**.
- Final host score: **3.0/120 official top-1 and top-2 task points (2.5%)**.
- Correct visible-public test outputs: **7/172 (4.07%)**.
- Charged rates: **1.54 official task points/hour** and **3.59 correct
  test outputs/hour**.
- The run emitted records for 43 task groups / 89 queries, but only **5 task
  programs passed training verification** and only **3 of those 5 tasks
  scored**.

The 43 returned task groups classify as:

| terminal class | tasks |
|---|---:|
| unchanged stub / no solver written | 36 |
| training-verified program committed | 5 |
| written program with runtime error | 1 |
| written program with training mismatch | 1 |

The last burst of returned records after the global cutoff is cancellation and
placeholder finalization, not useful solver throughput. It must not be counted
as evidence that 43 tasks were substantively attempted.

## Interpretation

The bounded c16 policy improved early delivery relative to the earlier physical
L4 calibration: the first task checkpoint arrived at 1,951.77 startup-inclusive
seconds, versus 2,673 seconds in the prior c16 run. The matched `38007db0`
solver stage fell from about 2,475 seconds to 1,067 seconds.

That speedup did not solve the main competition problem. Most trajectories used
their available time reasoning and never wrote `solver.py`. One failed task ran
2,327 seconds and produced roughly 92,000 reasoning characters before reporting
that the stub remained. Another ran 3,351 seconds, wrote a nearly correct
program, and missed only 2 of 324 training cells. The current ten-step unchanged
source guard does not provide an adequately early executable checkpoint under
L4 contention.

The next harness work should therefore measure interventions that make an early
executable candidate unavoidable and preserve it before longer refinement. More
global runtime without changing commit behavior is unlikely to raise solves per
charged hour enough.

## Evidence

- Dashboard receipt: `eval_out/opencode_public2h_c16_bounded_20260919/PROVIDER_STATUS.json`
- Final score: `eval_out/opencode_public2h_c16_bounded_20260919/HOST_FINAL_SCORE.json`
- Score-time curve: `eval_out/opencode_public2h_c16_bounded_20260919/HOST_SCORE_CURVE.json`
- Task terminal classes: `eval_out/opencode_public2h_c16_bounded_20260919/TASK_OUTCOMES.json`
- Provider final receipt: `eval_out/opencode_public2h_c16_bounded_20260919/FINAL_RECEIPT.json`

