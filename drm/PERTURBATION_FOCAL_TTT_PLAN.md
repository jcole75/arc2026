# DRM perturbation and focal-loss TTT plan

Date: 2026-08-13

## Execution status

A matched local first-stage screen was launched on the RTX 3090 in tmux
`drm_w1280_perturb_focal_screen_v4`.  It deliberately uses half of the final
anchor exposure (1,750 updates x batch 32 = 56,000 nominal examples) so that
clearly unhelpful treatments can be rejected before repeating 112,000-example
TTT.  Every arm is reset to the same immutable W1280 step-1.6M checkpoint,
uses seed 0 and the same online augmentation stream, and receives both clean
and fixed-noise AIRV-8 readouts.

The matched stream was audited directly with the exact seed, batch size, data
path, and first 1,750 loader updates used by the pilot. Among 56,000 presented
rows, 55,999 input/label/identifier triples were byte-distinct (99.9982%), with
7,852 of the 9,030 stored puzzle identifiers visited; there was one exact
collision. Thus the protocol is not repeatedly cycling a small materialized
view pool. Every revisit draws fresh dihedral, color, and translation
parameters, while resetting seed 0 for each arm makes the generated sequence
matched across treatments.

The preregistered pilot arms are clean control; perturbation annealed to zero
by 50% and 75%; coherent perturbation on only the first one or two THINK calls
with a clean WRITE call; focal gamma 2 from the start; and focal gamma 1 or 2
ramped in during the final quarter.  The focal factor retains its standard
gradient path; only its mean-one normalization denominator is detached.  This
preserves the ordinary per-example loss scale without turning focal loss into
mere fixed hard-cell weighting.
The implementation, launchers, selector, and schedule helpers are covered by
focused passing tests, and a real one-update W1280 focal smoke completed
successfully.  The pilot's
authoritative run root is
`/media/jcole75/8T/arc2026-runs/drm_w1280_perturb_focal_screen_20260813_v4`.

Only the pilot winner from each intervention family advances to the full
3,500-update protocol below, followed by a second seed and AIRV-32/128.  The
pilot is a rejection screen and must not be compared directly with the
112,000-example record as a model-quality result.

A fail-closed promotion worker is durably waiting in tmux
`drm_w1280_perturb_focal_promotions_v4`.  It selects at most one perturbation arm
and one focal arm by pass@2, pass@1, pass@8, then dense accuracy, and forbids a
deep-coverage improvement from compensating for a pass@2 regression.  A
pilot winner is reset to the immutable source and rerun for 3,500 updates
beside a freshly trained seed-0 clean control.
Only a full-dose winner receives AIRV-32/128.  Any surviving treatment is then
retrained with seed 1 alongside a newly trained seed-1 clean control; this
prevents augmentation-seed variation from being mistaken for replication.
The queued promotion root is
`/media/jcole75/8T/arc2026-runs/drm_w1280_perturb_focal_promotions_20260813_v4`.

The promotion worker originally referenced a historical seed-0 112,000-example
clean anchor whose declared checkpoint, data, optimizer, batch, LR schedule,
EMA, seed, and halt settings all matched. A stronger trace audit nevertheless
found zero exact matches across its 71 common logged updates through step
1,750 versus the current frozen control. That could reflect implementation or
loader evolution, but it is sufficient to reject the historical artifact as a
causal control. Before any promotion GPU work began, the idle waiter was
revised and restarted to train fresh seed-0 and seed-1 controls. The auditable
repair record is `protocol_revision_20260813.json` in the promotion root.

The pilot control is complete. Its clean AIRV-8 score is pass@1 `9.44%`,
pass@2 `13.89%`, pass@8 `17.22%`, dense accuracy `85.16%`, and LM loss
`0.7331`. Applying fixed inference-only RMS-`0.001` noise to the same EMA
checkpoint leaves pass@1/2/8 exactly unchanged and slightly reduces dense
accuracy to `85.11%` while increasing loss to `0.7344`. Fixed inference noise
therefore has no positive evidence in the first matched arm. The control TTT
took 3,114.74 seconds for 56,000 presentations (`17.98` examples/s); clean and
noisy AIRV-8 took 233.23 and 234.13 seconds. Inference peak memory was 6.34 GiB
allocated and 7.59 GiB reserved.

The halfway-annealed arm has now completed and fails the promotion gate. With
clean inference (the TTT-only view), it scores pass@1/2/8
`7.78/9.44/12.22%`, dense `84.86%`, and loss `0.7625`. Adding the fixed
RMS-`0.001` inference draw (the combined view) raises those exact scores to
`11.11/11.11/13.89%`, but pass@2 remains below the matched control's `13.89%`
and dense/loss remain worse at `84.91%/0.7617`. It is therefore rejected rather
than advanced. Training took 3,053.28 seconds and peaked at 19.54 GiB reserved;
each AIRV-8 evaluation took about 234 seconds and peaked at 7.59 GiB reserved.
The three-quarter anneal has completed and also fails the promotion gate. Its
clean and combined views both score pass@1/2/8 `9.44/9.44/11.11%`; dense/loss
are `84.85%/0.7402` clean and `84.81%/0.7380` combined. Against the matched
control, each loses 4.44 points of pass@2 and 6.11 points of pass@8. Boundary
verification proved `1.68e-9` perturbation at step 1,312 and exactly zero from
1,313 onward. Training took 2,851.91 seconds and peaked at 19.63 GiB reserved.
The one-noisy-THINK-cycle arm handed off cleanly and is running.

That one-cycle arm is now complete. Clean and combined inference both score
pass@1/2/8 `11.11/11.11/14.44%`. Dense/loss are `85.54%/0.7293` clean and
`85.58%/0.7304` combined. It improves pass@1 and dense accuracy versus control,
but loses 2.78 points of pass@2 and pass@8, so it fails the primary gate. TTT
took 2,845.59 seconds and peaked at 19.42 GiB reserved. The two-noisy-THINK-
cycle arm handed off cleanly and is running.

The two-cycle arm is now complete and negative. Clean and combined inference
both score pass@1/2/8 `8.33/11.11/11.11%`; dense/loss are `85.05%/0.7488`
clean and `85.00%/0.7525` combined. It loses pass@1, pass@2, pass@8, dense,
and loss versus control, so it is rejected. TTT took 2,847.46 seconds and
peaked at 19.46 GiB reserved. No perturbation-training arm survives the 56k
pass@2 gate. The focal-gamma-2-from-start arm handed off cleanly and is
running.

### Objective evidence matrix

This table is deliberately stricter than a launch checklist: an experiment is
complete only when its final EMA, paired atomic metric reports, runtime/memory
telemetry, and selection decision all exist.

| Requirement | Current evidence | Status |
|---|---|---|
| Matched clean baseline | Fresh seed-0 56k control, clean and fixed-noise AIRV-8, atomic metrics and finetune report | Proven |
| Inference-only fixed perturbation | Control checkpoint with RMS-`0.001` inference draw | Proven negative at 56k |
| TTT noise annealed to zero by halfway | Final EMA plus clean and combined AIRV-8 reports | Proven negative at 56k |
| TTT noise annealed to zero by three-quarters | Final EMA, boundary check, and paired atomic AIRV-8 reports | Proven negative at 56k |
| One noisy recurrence call with clean later calls | Final EMA and paired atomic AIRV-8 reports | Proven mixed but rejected at 56k |
| Two noisy recurrence calls with clean later calls | Final EMA and paired atomic AIRV-8 reports | Proven negative at 56k |
| Focal loss from the first update | Differentiable valid-cell implementation/tests pass; frozen arm actively training | In progress |
| Focal gamma 1/2 introduced in final quarter | Exact schedule-boundary tests pass; frozen arms queued | Awaiting empirical results |
| Full-dose confirmation and second-seed matched replication | Fail-closed promotion worker, fresh controls, and selection tests are ready | Awaiting pilot selection |
| Inference clean-tail perturbation | Isolated 6+2+8-clean and 2+2+12-clean integration passes 48 focused tests | Awaiting frozen queue release and empirical screen |
| Four-independent-L4 viability | Fail-closed `<20 GiB` reserved-memory gate is staged; completed 56k TTT/eval arms are below it | Partially proven; terminal winner still required |
| GH200/full promotion | Manual-review gate exists and cannot auto-launch | Not eligible until local replication passes |
| Final write-up and conclusions | Protocol, control, and halfway result are documented | In progress |

A fresh CPU-only verification on 2026-08-13 ran the primary training-noise,
focal-schedule, fixed-inference-perturbation, pilot-launcher, selector, and
promotion-launcher suites together: **67 tests passed in 4.79 seconds**. The
frozen source manifest was revalidated afterward, confirming the verification
did not alter the active experiment contract.

The v4 launch pins SHA-256 hashes for the loss, recurrent model, linear layer,
inference perturbation, training, fine-tuning, and evaluation implementations.
Every arm and the promotion worker revalidate that manifest before touching
the GPU.  A subsequent source edit therefore stops the queue rather than
silently mixing code snapshots.

The inference-refinement extension is being prepared without importing it into
the frozen v4 workflow.  Its isolated
`models/inference_weight_noise_schedule.py` helper uses one fixed seed and
direction across a trajectory, supports a full-noise hold followed by cosine
annealing, removes all caller controls for an exactly clean tail, and cleans up
the shared batch even if a model call fails.  Evaluator-loop integration is
intentionally deferred until the v4 source contract is released; adding it to
`pretrain.py` while the screen is active would invalidate every subsequent
arm.  This extension will supply the inference-step clean-tail arms described
in Experiment B rather than treating fixed whole-rollout noise as sufficient.

The complete evaluator integration is staged and tested in the external,
detached sandbox
`/media/jcole75/8T/arc2026-worktrees/drm-inference-clean-tail`.  It routes the
16 DRM diffusion calls through the schedule, rejects simultaneous legacy
fixed-noise and scheduled-noise modes, asserts exact call-count accounting,
and writes the realized schedule into evaluation metadata.  A prepared local
launcher waits for both v4 queues, compares control and the best perturbation
TTT checkpoint under 6+2-call and 2+2-call hold/anneal schedules at AIRV-8,
then gives only a passing winner AIRV-32/128 and a second matched inference
seed.  Its summary separately gates replication and a conservative 20-GiB
reserved-memory ceiling; it never launches a GH200 job automatically.  The
sandbox integration/launcher suite currently passes 46 focused tests, including
an actual recurrent-linear check that proves scale changes reuse one direction
and the clean tail restores logits bit-for-bit.  These
files must be copied into the primary worktree and revalidated only after the
frozen promotion queue releases its source contract.
The staged evaluator additionally publishes `metrics.json` through a flushed,
fsynced temporary file and atomic replace. Interruption tests prove that a
partial write preserves the prior valid report and removes the temporary file;
the expanded focused suite now passes 48 tests.
The handoff manifest is
`/media/jcole75/8T/arc2026-worktrees/drm-inference-clean-tail/integration_manifest.json`.
It records the synchronized primary bases (`pretrain.py`
`2ea5c0a2...`, `evaluate_checkpoint.py` `cdd0d622...`), every final sandbox
hash, the exact test command/result, and a fail-closed rule against overwriting
newer primary edits.

## Preliminary L4 deployment audit

All current treatments preserve the W1280 parameter count and deployed
16-call DRM graph.  Focal loss and optimizer-time/cycle-time perturbation are
training-only and add no inference state.  Fixed inference parameter noise
uses the existing in-place recurrent-matrix perturbation and does not retain a
second model copy.  The completed W1280 AIRV-128 noisy evaluation reported
6.34 GiB peak allocated and 7.59 GiB peak reserved at inference batch 128 on
the RTX 3090.  That leaves substantial capacity below a 24-GiB L4 even allowing
for runtime differences.  Nothing in the current matrix requires cross-GPU
communication: Kaggle can continue to use four independent processes, one per
L4.  Final promotion summaries will recheck measured peak memory and runtime;
an arm is rejected if its actual endpoint violates this contract.
The staged summary fails this gate closed: an empty evaluation set or any
missing, nonfinite, negative, or at-least-20-GiB reserved-memory measurement is
incompatible rather than silently passing.

## Literature-grounded interpretation

The matrix deliberately distinguishes three mechanisms that are sometimes
conflated:

- Lin et al.'s focal loss (`arXiv:1708.02002`) suppresses well-classified
  examples so a sparse hard subset is not overwhelmed.  ARC's many easy
  background cells make this plausible, but hard cells can also encode an
  incorrect global rule rather than useful minority signal.  This supports
  testing gamma 1 and 2 late, retaining a from-start control, and promoting
  only on exact task scores rather than lower dense loss.
- Plappert et al.'s parameter-space exploration (`arXiv:1706.01905`) relies on
  temporally coherent behavior from one parameter perturbation.  The DRM
  implementation follows that principle by holding one Gaussian direction
  across tied recurrent calls instead of injecting independent per-call
  noise.  The clean-cycle arms change only its magnitude and leave WRITE
  clean.
- Random weight perturbation and SAM optimize different objectives.  SAM uses
  an adversarial, gradient-derived perturbation and generally requires a
  second gradient evaluation; the present experiment uses inexpensive random
  relative-RMS noise.  SAM is therefore not a missing control for this
  factorial.  It becomes a separate follow-up only if random perturbation
  shows replicated value, because its roughly doubled training compute would
  otherwise be a poor use of the local and Kaggle constraints.

The literature does not establish the best schedule for DRM TTT.  It supports
the causal controls, coherent-noise semantics, focal gamma range, and clean
consolidation tests, while ARC-2 pass@2 remains the deciding evidence.

## Verified pilot result: focal gamma 2 from the first update

The from-start focal arm completed the frozen 1,750-update, 56,000-example
pilot without nonfinite weights or resource failures. At its step-1,000 atomic
recovery state, 28.34% of valid cells had above-mean normalized focal weight;
the maximum was 37.15. This does not meet the preregistered tiny-cell
concentration abort condition, and the run proceeded to its valid final EMA.

Clean AIRV-8 scored pass@1/pass@2/pass@8 of `9.44%/9.44%/12.78%`, dense
accuracy `85.59%`, and LM loss `0.5759`. Fixed RMS-0.001 inference noise scored
`11.11%/12.78%/12.78%`, dense `85.61%`, and loss `0.5714`. The matched clean
control remains `9.44%/13.89%/17.22%`, dense `85.16%`, and loss `0.7331`.
Thus focal loss produces a large dense-loss improvement but worse exact-grid
top-two and deep coverage, even when paired with inference noise. It is
rejected under the submission-first gate. Training took 2,827.18 seconds and
peaked at 18.80/19.48 GiB allocated/reserved; both evaluations remained at
7.59 GiB reserved, so this negative result is L4-compatible and not explained
by a reduced batch or memory failure. Late-quarter focal gamma 1 and gamma 2
remain the necessary tests of whether clean early adaptation avoids this
failure mode.

## Verified pilot result: focal gamma 1 in the final quarter

The late gamma-1 arm completed the matched 1,750-update pilot. It remained on
ordinary StableMax CE through step 1,313, ramped gamma to one over 125 updates,
and held full gamma thereafter. At step 1,500, the realized gamma was `1.0`,
37.78% of valid cells carried above-mean focal weight, and maximum normalized
weight was 14.56; all diagnostics were finite.

Clean and fixed-noise AIRV-8 both scored pass@1/pass@2/pass@8 of
`9.44%/9.44%/9.44%`. Their dense accuracies were both `85.12%`, with LM losses
`0.7385` and `0.7389`. The matched control remains
`9.44%/13.89%/17.22%`, so late gamma 1 loses both primary top-two and deep
coverage and is rejected. Training took 2,826.29 seconds at 19.81 examples/s,
peaked at 18.80/19.48 GiB allocated/reserved, and evaluation stayed at 7.59
GiB reserved. The result is L4-compatible but ineffective. Gamma 2 in the
final quarter remains the last focal pilot arm.

## Verified pilot result: focal gamma 2 in the final quarter

Late gamma 2 completed the matched pilot and reached full gamma `2.0`. Its
step-1,500 state had 41.12% of valid cells above mean focal weight, maximum
normalized weight 37.12, and no nonfinite diagnostics. Clean and fixed-noise
AIRV-8 both scored pass@1/pass@2/pass@8 of
`9.44%/11.11%/14.44%`. Dense accuracy was `85.27%/85.26%` and LM loss was
`0.7151/0.7133`. This is stronger than late gamma 1 but below the control's
`9.44%/13.89%/17.22%`, so it is rejected. Training took 2,825.02 seconds,
ran at 19.82 examples/s, and peaked at 18.80/19.48 GiB allocated/reserved.

The terminal selector therefore promotes neither perturbation nor focal loss.
The control wins the 56k pilot on the primary pass@2 and deep-coverage gates,
and the promotion workflow exits without full-dose replication or GH200 work.
This closes the optimizer-time/cycle-time perturbation and focal-loss branches
as negative under this checkpoint and exposure. The remaining inference
clean-tail schedule is still scientifically distinct: it tests whether early
exploration followed by exact clean denoising can help without changing TTT.

## Objective

Test whether stochastic recurrent-weight perturbation is most useful as an
early exploration mechanism when it is followed by a genuinely clean
consolidation phase, and whether a late hard-cell objective improves exact ARC
solutions after ordinary TTT has learned the broad transformation.

The primary endpoint is submission-style ARC-2 holdout30 pass@2. Pass@1,
pass@max, dense accuracy, shape accuracy, and LM loss are secondary diagnostics.
Query-micro scores must be labeled separately and must not be used as the
submission-equivalent headline.

## Fixed anchor protocol

- Source: immutable W1280 step-1.6M checkpoint.
- Training data: established `arc2_holdout30_aug300` corpus.
- Fresh online dihedral, color, and translation augmentation.
- Full-weight Adam-Atan2 TTT.
- Batch 32, 3,500 updates, 112,000 nominal presentations.
- LR peak `6e-5`, 500-update warmup, cosine decay to `6e-6`.
- Weight decay `0.1`; EMA `0.999`.
- Support auxiliary loss off; halt gradient detached.
- Evaluation seed and nested AIRV suites matched to the record run.

The existing clean control and existing partial-anneal perturbation run are
reused rather than retrained. The existing perturbation schedule warms up over
100 updates, holds relative RMS `0.001` through update 3,000, and cosine-anneals
toward zero at update 4,000. It is therefore still at half scale at the saved
3,500 endpoint and is not a clean-tail experiment.

## Experiment A: TTT-time perturbation annealing

Run only the two genuinely new schedules from the immutable source:

| Arm | Noise schedule | Purpose |
|---|---|---|
| Clean control | zero throughout | Existing anchor |
| Existing partial tail | warmup 0--100; hold to 3,000; zero at 4,000 | Existing non-clean endpoint |
| Clean half | warmup 0--100; hold to 875; cosine to zero at 1,750; clean 1,750--3,500 | Long clean consolidation tail |
| Clean quarter | warmup 0--100; hold to 1,750; cosine to zero at 2,625; clean 2,625--3,500 | More exploration, shorter clean tail |

All perturbation arms use coherent recurrent-matrix Gaussian noise at relative
RMS `0.001`, resampled once per optimizer update and held fixed across tied
recurrent calls. First evaluate every endpoint with **clean AIRV-8** so this
stage isolates what perturbation did during TTT. Rank by pass@2, pass@1,
pass@8, then dense accuracy. Confirm only the best new schedule at clean
AIRV-32 and AIRV-128. Also evaluate that winner with fixed inference noise at
AIRV-128 to measure interaction rather than assuming the same intervention is
helpful in both phases.

Promotion requirement: improve pass@2, or tie pass@2 while improving pass@1
without reducing deep exact coverage. Dense or LM-loss gains alone do not
promote an arm.

## Experiment B: perturbation over inference refinement steps

The current evaluator mutates recurrent parameters once and keeps the same
draw for the entire rollout. Add a reversible, auditable perturbation schedule
that retains one fixed Gaussian direction but changes only its magnitude over
the 16 DRM denoising steps:

| Arm | Relative noise by denoising step |
|---|---|
| Clean | all 16 steps at zero |
| Fixed | all 16 steps at `0.001` (existing behavior) |
| Early half | steps 1--6 at `0.001`, steps 7--8 cosine to zero, steps 9--16 clean |
| Early quarter | steps 1--2 at `0.001`, steps 3--4 cosine to zero, steps 5--16 clean |

Run this as inference-only replay from the best TTT checkpoint selected in
Experiment A. Screen at AIRV-32, then confirm the winner at AIRV-128. Use the
same candidate views and seed across arms. Restore exact clean parameters after
each rollout and record the realized relative RMS at every refinement step.

This tests exploration followed by clean denoising directly. It should precede
within-forward recurrence scheduling because it does not alter the internal
gradient path or physical block-call semantics.

## Experiment C: perturbation over tied recurrent calls

This is feasible but is a second-priority implementation. Preserve one coherent
noise tensor per optimizer update or inference trajectory and scale it by the
recurrent-call index rather than resampling it. The `L`-cycle index resets
inside each of the model's three `H` cycles, so these four-call patterns apply
**within every H cycle**, not once over the complete 15-call forward. For the
four THINK calls in each H cycle, test:

- fixed: `[1, 1, 1, 1]`;
- noisy first half, clean finish: `[1, 1, 0, 0]`;
- smooth clean finish: `[1, 2/3, 1/3, 0]`.

Thus the binary pilot arms realize `[1,0,0,0,WRITE=0] x 3` and
`[1,1,0,0,WRITE=0] x 3`. They reintroduce the same coherent direction at the
start of each H cycle but always end every cycle—and the full forward—with
clean THINK/WRITE calls.

The WRITE call must always be clean. Initially test this at inference only from
one frozen checkpoint. If it improves pass@2 or candidate coverage, port the
same call schedule to TTT. The implementation must expose the scale explicitly
to each recurrent call; repeatedly mutating Parameters during one autograd
graph is not acceptable. Unit tests must prove that the Gaussian direction is
identical across calls, the requested scale is applied, the final call is
exactly clean, and a zero schedule reproduces the original logits bit-for-bit.

## Experiment D: late focal StableMax loss

There is no focal primary loss in the current DRM implementation. Add a
StableMax-compatible focal form on valid target cells:

`L_focal = -(1 - p_target)^gamma * log(p_target)`

where `p_target` is derived from the existing StableMax log-probability. Keep
the existing valid-cell and per-example normalization, and renormalize focal
weights to mean one over valid cells so the experiment does not silently lower
the effective learning rate. Do not apply focal weighting to halt loss,
padding reconstruction, EOS weighting, or auxiliary losses.

Use a late schedule: ordinary StableMax CE through update 2,625 (75% of TTT),
then linearly ramp the focal coefficient over 250 updates and hold it through
3,500. Screen:

| Arm | Late focal setting |
|---|---|
| Control | no focal term |
| Focal-1 | `gamma=1` |
| Focal-2 | `gamma=2` |

Start with clean TTT, not perturbation, to isolate the loss. Evaluate AIRV-8
from the same seed and promote at most one arm to AIRV-32/128. Log easy versus
hard-cell loss mass, mean target probability, focal-weight quantiles, gradient
norm, and exact accuracy. Abort an arm if normalized focal weights become
non-finite or concentrate excessively on a tiny number of cells.

Focal loss has a credible rationale here: ARC outputs often contain many easy
background cells, while exact success can depend on a few persistently wrong
cells. The risk is equally real: the remaining hard cells may reflect a wrong
global rule, in which case focal loss amplifies irreducible errors and damages
structure. That is why it is late, normalized, and tested separately first.

## Interaction and stopping rule

Do not run the full perturbation-by-focal factorial. If and only if Experiment
A and Experiment D each produce a promoted arm, run one interaction:

- winning clean-tail perturbation schedule;
- winning late focal schedule;
- otherwise identical fixed anchor protocol.

Screen AIRV-8 and confirm at AIRV-128 only if it exceeds both component arms at
pass@2 or ties pass@2 while improving pass@1. Stop if neither clean-tail
schedule improves the clean control, or if neither focal arm improves exact
ranking despite better dense loss.

## Recommended execution order

1. Finish the already-running W1280 weight-noise AIRV-128 measurement.
2. Run the two TTT clean-tail schedules locally on the RTX 3090.
3. Implement and replay denoising-step inference annealing on the selected
   checkpoint.
4. Implement and screen late focal loss.
5. Test recurrent-call scheduling only if inference-step annealing shows a
   useful exploration-to-clean pattern.
6. Run the single interaction arm only if both parent interventions promote.

This sequence uses saved checkpoints aggressively, keeps the expensive
AIRV-128 gate narrow, and separates exploration, consolidation, and hard-cell
reweighting well enough to support a causal interpretation.

## Terminal outcome (2026-08-14)

The matched W1280 pilot and its inference clean-tail extension are complete.
All arms used the same step-1.6M source, 56,000 online-augmented TTT
presentations (`55,999/56,000` unique serialized examples), Adam-Atan2,
batch-adjusted exposure, EMA, and AIRV-8 screening. The control won with
pass@1 `9.44%`, pass@2 `13.89%`, pass@8 `17.22%`, dense accuracy `85.16%`, and
LM loss `0.7331`.

Neither optimizer-time annealing schedule promoted. Annealing noise to zero by
halfway reached pass@2 `9.44%`; annealing by three-quarters reached `9.44%`.
Within-forward recurrence scheduling was also negative: perturbing only the
first THINK call per H cycle reached pass@2 `11.11%`, while perturbing the first
two reached `11.11%`. The former improved dense accuracy to `85.54%` and
pass@1 to `11.11%`, but the required primary pass@2 gate correctly rejected
it.

Focal loss did not promote. Gamma 2 from the first update reached pass@2
`9.44%`; final-quarter gamma 1 reached `9.44%`; final-quarter gamma 2 reached
`11.11%`. Their lower LM losses did not translate into submission-style exact
coverage, supporting the concern that hard-cell weighting can amplify cells
from an incorrect global rule rather than fix that rule.

The final inference factorial compared ordinary clean and fixed-noise pilot
rows with two coherent clean-tail schedules on both the clean control and the
one-cycle perturbation-TTT checkpoint. On the control checkpoint, both
clean-tail schedules exactly tied ordinary clean inference at pass@1/2/5/8
`9.44/13.89/13.89/17.22%`. On the perturbation-trained checkpoint, both
reached pass@1/2/8 `11.11/11.11/14.44%`; the more aggressive clean tail reduced
pass@5 from `14.44%` to `11.11%`. No treatment repaired the pass@2 deficit.

The terminal selectors therefore promoted no perturbation arm, no focal arm,
and no inference clean-tail arm. They consumed no AIRV-32/128 confirmation and
no GH200 compute. Pilot TTT peaked at `19.48` GiB reserved and scheduled
inference at `7.61` GiB, satisfying the conservative per-process `<20` GiB L4
gate, but deployability alone is not evidence of utility. The current decision
is to stop this branch and retain the ordinary control recipe.

The final inference selector uses explicit seed-`20260803` ordinary-clean
replays for both checkpoints, matching the temporal schedules' evaluation
seed. Those rows reproduced the earlier seed-0 clean metrics exactly. This
closed a late audit gap without changing any ranking or promotion decision;
the earlier selector snapshots remain in the run directory with
`pre_seed_match_audit` suffixes.

Authoritative artifacts:

- `/media/jcole75/8T/arc2026-runs/drm_w1280_perturb_focal_screen_20260813_v4/summary.json`
- `/media/jcole75/8T/arc2026-runs/drm_w1280_perturb_focal_promotions_20260813_v4/summary.json`
- `/media/jcole75/8T/arc2026-runs/drm_w1280_inference_clean_tail_20260813_v1/summary.json`
- `/media/jcole75/8T/arc2026-runs/drm_w1280_inference_clean_tail_20260813_v1/seed_match_audit_20260814.json`
