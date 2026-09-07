# Qwen3.8 natural-program RL and token-efficiency status

Last refreshed: 2026-09-02 06:20 CDT (2026-09-02 11:20 UTC).

## Decision scope

This work targets a faster ARC-AGI-2 executable-induction policy for the
NVARC-plus-OpenCode Kaggle cascade. It uses ARC-AGI-2 public training tasks
only. Generation receives challenge JSON without solution labels; public
solutions are opened host-side only after generation has finished. Evaluation
and holdout labels are neither training data nor routing feedback.

Nothing in this note is promoted to the Kaggle notebook on a preference metric
alone. Promotion requires fresh, task-disjoint executable generation and then a
matched OpenCode/tool-harness gate.

## Correctness DPO sweep

The authoritative natural corpus contains 800 independently sampled programs
over 144 public-training tasks. It yielded 39 correct-versus-executable-wrong
pairs on 24 mixed-outcome tasks, split by task into 18 training and six
validation tasks. The GH200 sweep is terminal and checksum-sealed. It varied
beta, learning rate, summed versus mean-token log probability, and checkpoints
4/8/16/32.

Terminal pair-level evidence so far:

| Arm | Best observed checkpoint | Relative task accuracy | Mean relative margin |
| --- | ---: | ---: | ---: |
| summed, beta 0.10, lr 5e-6 | 8 | 0.833 | +0.557 |
| summed, beta 0.03, lr 5e-6 | 32 | 0.667 | +0.830 |
| summed, beta 0.30, lr 5e-6 | 16 | 0.667 | +0.205 |
| summed, beta 0.10, lr 1e-6 | 16 | 0.667 | +0.330 |
| summed, beta 0.10, lr 2e-5 | 8 | 0.667 | +2.545 |
| mean-token, beta 0.10, lr 5e-6 | 32 | 0.667 | +0.0036 |

Beta 0.30 is terminal. Its checkpoint-16 relative task accuracy tied the other
completed arms, but its relative-margin shift was much smaller; checkpoint 32
fell to 0.500 task accuracy despite reaching a +0.261 mean relative margin.
The 1e-6 learning-rate arm is terminal. Its checkpoint 16 tied the best
relative task accuracy, while checkpoint 32 fell to 0.500. The 2e-5 arm is
also terminal: checkpoint 8 tied the best relative task accuracy, while steps
16 and 32 fell to 0.500 despite much larger positive margins. The final
mean-token arm is terminal; steps 16 and 32 reached 0.667 relative task
accuracy but made only a tiny normalized-margin shift and did not enter the
three-candidate generation gate. These values do not measure ARC solves. A
relative margin is:

`(adapter chosen logp - adapter rejected logp) - (base chosen logp - base rejected logp)`

A positive value means the adapter shifted toward the correct program relative
to the frozen base. It is a training diagnostic, not a calibrated correctness
probability. The sweep selected exactly three pair-level candidates for the
disjoint generation gate: `sum_base` at steps 8 and 32, and `sum_lr2e5` at
step 8. The gate compares the base with those three adapters on a disjoint
24-task public-training panel, with fixed K=4 sampling and host-only
verification. A checkpoint advances only if it adds solve@4 coverage, or ties
solve@4 while using at least 15% fewer completion tokens, with no solve@1 or
protocol regression.

The first generation-gate launch failed closed before model handoff because an
OpenCode successor waiter was already active and the ownership guard correctly
refused two simultaneous ARC owners. No generation directory was created, the
production server was never stopped, and the attempt is infrastructure-only,
not model-quality evidence. It is preserved remotely at
`/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901_failed_preflight1_20260902`
and locally at
`/media/jcole75/8T/arc2026-runs/qwen38_natural_dpo_generation_gate24_preflight_failed1_20260902`.
The local mirror's `SHA256SUMS` hash is
`be31f61cf96a48952756299cecdb7672325d82af335f2c4545a331efad080c725`.

The exact plan was relaunched only after removing that ownership conflict and
is now terminal, independently scored, checksum-sealed, and collected. All
four arms completed 96/96 requests with zero request errors. The exact
production Qwen3.8 server was restored before host-side scoring opened the
public-training solutions. The live plan SHA256 is
`e5d04b49abdd30ee48962acea27fde44ac59044efbf4ec84acc955e2954284a7`.

| Generation arm | Official solve@1 | Official solve@4 | Exact tasks@4 | Query hits@4 | Completion tokens | Token change vs base | Exact solves/hour@4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen base | 2.5/24 | 6.5/24 | 6 | 8 | 289,647 | -- | 32.14 |
| summed, step 8, lr 5e-6 | 4.5/24 | 6.0/24 | 6 | 8 | 261,327 | -9.78% | 26.24 |
| summed, step 8, lr 2e-5 | 3.5/24 | 6.0/24 | 6 | 8 | 229,683 | -20.70% | 28.22 |
| summed, step 32, lr 5e-6 | 1.0/24 | 5.0/24 | 5 | 6 | 259,563 | -10.38% | 23.06 |

The decision is `NO_GENERATION_PROMOTION`. The high-learning-rate step-8 arm
did achieve the largest efficiency gain, fewer length stops (5 versus 15), and
better normalized executable syntax (79/96 versus 67/96), but it lost 0.5
official solve@4 point and therefore cannot advance. The ordinary step-8 arm
also lost 0.5 solve@4 point, while step 32 lost 1.5 points, one exact task, and
two query hits. This is why the stricter promotion check includes solve@4
official task-macro and query-hit non-regression in addition to solve@1 and
exact-task coverage: token savings cannot compensate for lost official
coverage.

The immutable local archive is
`/media/jcole75/8T/arc2026-runs/qwen38_natural_dpo_generation_gate24_gh200b_20260901`.
Its `SHA256SUMS` verifies in place and has SHA256
`44bc90fa53c21b5d4a0b98abb04c2bfb44a4a4f9b9c00f87b33f054a7a41a1ad`;
the authoritative `GENERATION_GATE_SUMMARY.json` has SHA256
`dab6d05a9e761bb0f0d14a4effd1eb47abbbacc197b46a6e6f350e82868d420e`.
The audit wrote `LOCAL_AUDIT_COMPLETE`, which released the dependent
commit-rescue experiment without another model-server handoff collision.

## Independent brevity lane: rejected after canonicalization

Correctness and brevity are intentionally separate. Summed sequence log
probability has a mechanical length effect, so mixing correct-versus-wrong and
shorter-correct-versus-longer-correct pairs would make the result ambiguous.

Across the same 800 attempts, 20 tasks have at least two independently exact
programs separated by at least 10% in generated completion tokens. The frozen
brevity corpus contains 29 pairs, split into 16 training and four validation
tasks. Both sides of every pair are executable and exact. The median selected
token reduction is 45.25%, the mean is 50.36%, and the observed range is
10.32%-92.74%.

Artifacts:

- corpus: `eval_out/qwen38_natural_direct_dpo_brevity20_20260901`
- corpus manifest SHA256: `2f0343b65f84490421ec972c8de78f82687b300a52d322979ccf0692367a9cfb`
- preregistered plan:
  `docs/experiments/qwen38_natural_brevity_dpo_sweep_plan_20260902.json`
- plan SHA256:
  `bbe11cf06f1b198827a8b188a3cd961016f3415bdd4d863573e035ef87c0a93b`

The raw gap was then audited under safe source canonicalization before spending
GPU time. Every chosen and rejected program was parsed, stripped only of
comments and module/function/class docstrings, formatted with `ast.unparse`,
and re-executed in the pinned verifier. Dead-code elimination, import
reordering, constant folding, and algorithm rewrites were forbidden. All 58
canonical programs remained exact.

That audit rejects a dedicated brevity-DPO sweep. The median code-token saving
fell from 46.30% before canonicalization to 2.27% afterward; the canonical mean
was 8.02%. Only 15/29 original choices remained shorter, while 14/29 reversed
and became longer than their rejected partner. None of the pairs were exactly
AST-equivalent, but the original length preference was still overwhelmingly a
docstring/comment/formatting signal rather than a stable compact-algorithm
signal. This is below the preregistered 15% surface-form threshold and far
below the 25% meaningful-behavior threshold.

The analysis did not stop at the flawed raw-token pairs. A second pass rebuilt
the opportunity from all 82 exact candidates across all 29 solved public
training tasks, canonicalized and reverified every candidate, and deduplicated
within task by structural AST hash. Twenty-one tasks had at least two
structurally distinct canonical exact programs. Their shortest-to-longest
canonical gap had a 20.78% median and 29.45% mean, but only seven tasks retained
the stronger >=25% target and 17 retained >=10%. A seven-task strong-signal
preference corpus is too small for a task-disjoint train/validation DPO pilot;
the broader 10% set remains marginal and risks fitting task-specific style.

Decision: do not train the standalone brevity DPO from the current data. Retain
shortest verified targets in compact SFT, where formatting is part of the
supervised target, but do not spend a GH200 arm learning these small or unstable
pair preferences. Revisit only after coverage-first sampling produces at least
12 public-training tasks with >=25% canonical gaps.

Canonical audit artifacts:

- analyzer: `scripts/analyze_qwen38_brevity_canonical_gap.py`, SHA256
  `908783193ef2cd8012181585ea1671e4b4b364b15d16481c45f0ed4ae3f21ecf`;
- focused tests:
  `src/tests/test_analyze_qwen38_brevity_canonical_gap.py`, SHA256
  `4f9f1d83d80a15178126d505c43887a3e0c4c849a7944d6614ca766b820daf22`;
- report:
  `eval_out/qwen38_natural_brevity_canonical_gap_v1_20260902/report.json`,
  SHA256
  `24f144503efe41985a4306030567df44c5256dfe7d423098acb77e88ce03d5dc`;
- checksum-sealed archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_natural_brevity_canonical_gap_v1_20260902`;
- archive `SHA256SUMS` SHA256:
  `f49abb341b311e82f4a22d6de158fdc59f7273b4159b765d774da45a09d319c9`.

Canonical redesign artifacts:

- analyzer: `scripts/analyze_qwen38_canonical_brevity_redesign.py`, SHA256
  `b56f352a1e99af8f268fc35897e79fac67650501015fbb53fc22e76b21309722`;
- report:
  `eval_out/qwen38_canonical_brevity_redesign_v1_20260902/report.json`, SHA256
  `4e1a3a2e9996c1cb6309dfbc1f6a74c81862277d63fba5007929ce6eee09b4ef`;
- checksum-sealed archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_canonical_brevity_redesign_v1_20260902`;
- archive `SHA256SUMS` SHA256:
  `1b7c6bcf011b378c13ee1e2dcdd6dfc57b1520898f96acd503b99a3e18ea7d68`.

## Verified compact SFT warm start

The older public64 OpenCode teacher run produced no public-test-exact programs,
so its compact SFT corpus was empty. The new natural direct sampling changes
that evidence: it produced 82 exact candidates across 29 public-training tasks.
The initial raw-source selection was still a poor efficiency target: its 29
assistant programs contained 35,798 Qwen3.8 code tokens, and most rows retained
comments or docstrings. The replacement corpus selects the shortest
reverified canonical program per task from all 82 exact candidates. It removes
only comments and module/function/class docstrings through AST normalization,
then relies on the already-pinned executor verification for every candidate.
The resulting task-disjoint 23-train/6-validation corpus contains 6,259 code
tokens, an 82.5% reduction from the raw predecessor while preserving all 29
exact tasks. This is a materially better compact-policy training target.

Artifacts:

- corpus: `eval_out/qwen38_canonical_direct_sft29_v2_20260902`
- corpus manifest SHA256: `b6bbbf3f1904f34a588a7bc89124b40e6769147c7d34e61e1fa36d53cee5a21d`
- builder: `scripts/build_qwen38_canonical_direct_sft_corpus.py`
- builder SHA256:
  `7d7bc58aa4ad2ea8c43f46607330b3a38304077a5eb253fb762672a820e5fac3`
- checkpointed trainer:
  `scripts/train_qwen38_natural_direct_sft_checkpoint_arm.py`
- trainer SHA256:
  `2d4be9b2675635a685f920c048502cd131338c7959f030cd4d5e230d2807e5c3`
- preregistered training plan:
  `docs/experiments/qwen38_natural_direct_sft_checkpoint_plan_20260902.json`
- training plan SHA256:
  `ed452c076ef7460a3be8c81e394662eefa1140100d1d01f26ca3521a015a294d`
- builder tests: `src/tests/test_build_qwen38_canonical_direct_sft_corpus.py`,
  SHA256 `49db9e9a2d7db7a3a0dd2b1a21544228db04b9ed76d1f80023956c874f41b641`
- trainer/corpus/split, plan-binding, and assistant-only target tests:
  `src/tests/test_train_qwen38_natural_direct_sft_checkpoint_arm.py`, SHA256
  `0ebec29625ff9ea5025ad3b6b28626c276eee19c98ca4440cf625d17bba4f15b`
- checksum-sealed archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_canonical_direct_sft29_v2_20260902`
- archive `SHA256SUMS` SHA256:
  `42dd9753f539d416a24206ca843f0267b779a050581eb860e4359a0acd98c68d`

The corpus and trainer are staged but not launched on GH200B at
`/home/ubuntu/arc2026-staged/qwen38-canonical-sft29-20260902`. The first CPU-only
preflight failed closed because the shared training environment had Jinja2
3.0.3, below the Transformers chat-template requirement. The shared
environment was not changed. A staging-local pinned Jinja2 3.1.6 wheel
(`85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67`)
fixed the dependency through `PYTHONPATH`. The repeated preflight passed
without touching CUDA: 23 train and six validation tasks, longest full
sequence 1,094 tokens, longest assistant target 725 tokens, assistant-only
loss, and checkpoints 4/8/16/32. The remote stage manifest verifies at SHA256
`2d3a3095a4abeaef9ef243ca88119e309f6d8d31c30fa93eee21ad12b6dae3fe`.
The controller receipt is
`docs/experiments/qwen38_canonical_sft29_gh200b_staging_receipt_20260902.json`;
the controller copy of the remote manifest is
`docs/experiments/qwen38_canonical_sft29_gh200b_stage_SHA256SUMS_20260902`.
The fail-closed three-arm launcher passes `bash -n` and `shellcheck`, verifies
the exact zero-request production container before handoff, restores it on
every exit path, and marks validation cross-entropy as diagnostic-only. The
commit-rescue audit released the checksum-bound successor at 05:38:52 UTC. All
three repeated CPU/tokenizer preflights passed. At 05:39:37 UTC the launcher
stopped only the exact zero-request production vLLM container and began the
`sft_lr5e6` BF16 training arm. That arm completed all 32 optimizer updates at
05:50:50 UTC. The `sft_lr1e5` arm then passed the same
longest-sequence/corpus/plan preflight and recorded its first optimizer update
at 05:51:54 UTC. The training service remains live under PID 19088. Production
restoration remains an exit trap and the controller audit remains mandatory
before any checkpoint is treated as usable.

There were two fail-closed orchestration corrections before training. First,
the commit-rescue launcher preserved the already-running production server but
did not emit the `SERVER_RESTORED` marker expected by its collector and the SFT
waiter. The controller verified the checksum-sealed archive and the live exact
`qwen38-nvfp4` API before atomically writing the missing state marker. Second,
the SFT ownership guard refused launch while the Round-A successor was already
in systemd's `activating/start` dependency state. That queued job was stopped
without running, the same checksum-bound SFT service was restarted, and Round A
was queued again only after SFT had passed ownership checks and entered
training. No model request, training update, or production artifact was lost.

Queue artifacts:

- receipt:
  `docs/experiments/qwen38_canonical_sft29_gh200b_queue_receipt_20260902.json`;
- queue manifest SHA256:
  `596c2b06ddd6a4a2503be6c429b84fb114dbaaa3c8d2ca3e456fb7d6b6f48a81`;
- waiter:
  `scripts/wait_launch_gh200b_qwen38_canonical_sft29_after_commit_rescue_20260902.sh`,
  SHA256
  `822e4fd6acf699f1bd6ca94b76690c99156d2e4ccf73d1768d6a39cc015d9bd1`;
- service unit:
  `scripts/arc-gh200b-qwen38-canonical-sft29-sweep-20260902.service`, SHA256
  `b95eace5b21906cff86b6a6dee9f2aae96a91a4425275971a000d15eed538c80`.

The controller-side SFT collector is also active. It waits without touching the
GPU, requires `SWEEP_COMPLETE` plus restored production, verifies all 12
checkpoint receipts and finite diagnostic losses, mirrors the remote tree,
seals an immutable archive, and only then writes remote
`LOCAL_AUDIT_COMPLETE`. It explicitly records that loss is diagnostic and that
no checkpoint is promoted before executable generation.

- collector:
  `scripts/collect_audit_qwen38_canonical_sft29_sweep_20260902.sh`, SHA256
  `afeac9fe1350ca7d74e4952b97d3773e2ba6a1f016f69c5318c907e5604bc75e`;
- controller service:
  `scripts/arc-collect-qwen38-canonical-sft29-sweep-20260902.service`, SHA256
  `31a7ab739d17b51747e71bba6ffb302a98c2646f9682c131afedecdb3eb615e4`.

Checkpoint selection is now preregistered rather than delegated to validation
loss. All 12 learning-rate/checkpoint combinations first receive a K=1 screen
on the six frozen public-training validation tasks (72 requests); at most four
advance to a K=4 confirmation (at most 96 requests), and at most two advance to
the independent disjoint24 K=4 gate (at most 192 requests). Ranking is
quality-first: official task-macro, exact tasks, and query hits precede syntax,
tokens, checkpoint age, or learning rate. Public-training solutions are opened
host-side only after label-blind generation and are explicitly development
labels, not unbiased score evidence. The disjoint gate reuses the checksum-
sealed 96-request base from the completed DPO audit rather than burning another
redundant base arm. A candidate may reach the matched harness only with at
least 5/24 exact tasks, 5.5 official points, seven query hits, 2.0 solve@1
points, clean protocol, and either 2x exact solves/hour or 3x fewer completion
tokens. Notebook promotion remains stricter: the complete NVARC-union harness
must preserve official points, exact tasks, and query hits while improving
points per L4-hour.

Selection artifacts:

- plan:
  `docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_20260902.json`,
  SHA256
  `6a885aaed946398efee39f801127e2d65a32762ab663d8c1fbd3bec951657f78`;
- deterministic host-side selector:
  `scripts/select_qwen38_canonical_sft_checkpoints.py`, SHA256
  `6b13d8a0de5c3dc068b96360e44a900ea939174f0e07910f511490384f17b50e`;
- selector tests:
  `src/tests/test_select_qwen38_canonical_sft_checkpoints.py`, SHA256
  `a4daf4f62e29d5d3a6f01f1c6604469cc0459c4ae816ab2fe3a90b8018a4dabf`.
  The focused corpus/trainer/selector suite passes 11 tests.
- checksum-sealed preregistration archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_checkpoint_selection_plan_20260902`;
- archive `SHA256SUMS` SHA256:
  `ed042984e988f6d9714cfb776d411679cc57cf113dd5ad0de1ffb6585c428c7a`.

The immutable selection plan above is retained as the first preregistration,
but it is superseded for future checkpoint selection by a replicated version-2
plan. The revision does not change the queued training sweep. It changes how
trained checkpoints are judged:

- all 12 checkpoints and the frozen base receive two seeds on each of the six
  development tasks;
- selection first chooses one checkpoint within each learning-rate family,
  avoiding a noisy global K=1 cutoff;
- the three family winners and base receive two new seeds, giving four pooled
  samples per task;
- no checkpoint advances unless pooled and sample-average official points,
  exact tasks, query hits, and executable validity all match or exceed base;
- the former DPO disjoint24 panel is not reused for a new decision. A new
  disjoint eight-task matched OpenCode crossover and then a new untouched
  24-task confirmation are required.

The revised plan is
`docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_v2_20260902.json`,
SHA256
`ac5f7d4060bebcd25036d874bd87ca5800dc50d58fb66a2757d875a31a29f9fa`.
This version also records an important target-alignment limit: the current SFT
corpus teaches a compact raw `transform(grid)` program, while production
OpenCode acts through write/edit tool calls. The sweep is therefore a direct-
program capability warm start, not proof that the model learned the production
action syntax. No checkpoint can reach the notebook on the direct-generation
screen alone; it must improve the exact OpenCode tool loop under matched
base/treatment settings. A later action-policy SFT or AWBC corpus must serialize
the exact production write/edit action and may not invent hidden reasoning.

The replicated selector is implemented in
`scripts/select_qwen38_canonical_sft_checkpoints_v2.py`, SHA256
`9c35e559c86b6f6f3da5228a69e9383fa71a949531671a79eec129b762a3ff33`.
It requires a frozen base in both rounds, validates exact task/sample coverage,
recomputes pooled and per-seed official metrics from scored attempts, chooses
one winner per learning-rate family, and rejects token-efficient candidates
with any pooled or sample-average quality regression. Its focused four-test
suite is
`src/tests/test_select_qwen38_canonical_sft_checkpoints_v2.py`, SHA256
`7e420d01701107ea724fef919acecf5fcb17db2edeba47570ef714ffeeb3f3c1`.
The plan, selector, and tests are checksum-sealed at
`/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_checkpoint_selection_plan_v2_20260902`;
its `SHA256SUMS` SHA256 is
`7e3d0e4dcd84bbcc31f3a7f989ca05a975dff5b6a72994ff7d4ebe9ad80162ee`.

Round-A generation is also staged and dependency-queued so the GH200 does not
sit idle after the SFT sweep. It cannot start until the commit-rescue gate, SFT
sweep, production-server restoration, and controller-side SFT audit have all
completed. The first post-handoff restart encountered the pre-existing failed
queue root and exited before generation. That metadata-only root is preserved
as `qwen38_canonical_sft_round_a_dev6_k2_gh200b_20260902_failed_queue1`.
The clean queue was then recreated under PID 21049 and the controller collector
was restarted under PID 2250623. It remains in `activating/start`, waiting on
SFT terminal markers; it has not launched generation or touched the model
server. It runs one frozen base plus all 12 checkpoints for
two samples on each of the six validation tasks: 156 label-blind requests in
total. All adapters are registered in one BF16 vLLM handoff to avoid 12 model
reloads; only one LoRA may be active in a request batch. Solutions are absent
from the remote generation bundle and are opened by the controller only after
all 13 arms have terminal generation markers.

- Round-A plan:
  `docs/experiments/qwen38_canonical_sft_round_a_dev6_k2_plan_20260902.json`,
  SHA256
  `40a3f32f3af3474fe44108ebdf43c80ba925d9312fa0bc5aa201b46b9ff7113d`;
- remote stage manifest SHA256:
  `2f3be4fa4635babf4d6b4c6c3303da1f6b7f568bab7c042e0c1953047533fd79`;
- queue receipt:
  `docs/experiments/qwen38_canonical_sft_round_a_gh200b_queue_receipt_20260902.json`;
- remote service:
  `arc-gh200b-qwen38-canonical-sft-round-a-dev6-k2-20260902.service`;
- controller collector:
  `arc-collect-qwen38-canonical-sft-round-a-dev6-k2-20260902.service`.

The exact Round-A preregistration, stage manifest, queue receipt, launcher,
collector, and selector are sealed at
`/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_round_a_dev6_k2_prereg_20260902`;
its `SHA256SUMS` SHA256 is
`7d247be16a0479313648ffaa05d0bd31c4f94f02e3f4db532e68d5ff125a30f3`.

The controller will score every arm with the pinned executor, invoke the
replicated selector, seal the result, and only then release any Round-B work.
Round A is development selection, not promotion or Kaggle evidence.

This is a candidate warm start, not a promoted model. It is useful because a
policy that already emits executable compact code is a better substrate for
on-policy repair or preference training than the current long, no-write
OpenCode trajectories. The plan compares learning rates 1e-6, 5e-6, and 1e-5
at updates 4/8/16/32 with assistant-only loss. Validation cross-entropy is only
a diagnostic; at most two checkpoints may enter the fresh generation gate.
The original focused readiness suite passes 11 builder/SFT/selector tests,
including a binding
that proves the 24-task generation panel is disjoint from all 29 compact-SFT
tasks. The broader current journal, efficiency, brevity-canonicalization, SFT,
AWBC, trainer, commit-rescue, and OpenCode protocol check is 138 passing with
one unrelated skip; the new replicated selector adds four focused passing
tests. This is static/training-contract
evidence, not GPU training or executable-generation evidence.

## Transfer from ARC-3 research and current harness implications

The transferable ARC-3 idea is not unrestricted long reasoning. It is a small
state/action journal with externally verified outcomes: preserve the visible
task state, the candidate program, verifier status, and the next solver/repair
action; prefer actions with higher verified advantage and lower token cost;
switch to deterministic host execution immediately after verification passes.

The ARC-3 strategy review also cautions against uniform next-action behavior
cloning: raw trajectories contain hesitation, redundant exploration, and
mistakes. The ARC-2 analogue is to train on verifier-conditioned state/action
transitions rather than entire transcripts. A state is the visible task plus
the host-owned solver/verifier journal; an action is a complete initial commit,
a bounded repair, accept, or abort; advantage comes from the change in visible
training verification and eventual host-side official score. This directly
supports the prepared verifier-weighted behavior-cloning lane and the
commit-now rescue gate, without importing ARC-3 game mechanics.

Existing ARC-2 evidence rejects the untrained shortcuts:

- stateful successive reveal used roughly ten times the generated tokens and
  nine times the server time of full context, with no added solve;
- low-reasoning cheap-first did not write a solver even after six steps;
- second full OpenCode rollouts added substantially less coverage per hour than
  first-pass breadth.

Therefore the next harness experiment should test a trained compact policy, not
another prompt-only reveal or low-reasoning variant. The deployment loop should
be one compact solver request, immutable training verification, at most one
full-file repair request with bounded diagnostics, then deterministic host-side
test execution. The primary endpoint is exact solves per hour; token reduction
is secondary unless coverage is retained.

## Pro review: verifier-controlled OpenCode

The current external strategy review agrees that the main opportunity is not
another free-form reasoning-level change. OpenCode should become a
verifier-controlled solve-and-repair policy whose host owns the authoritative
state. The concrete design to test is:

1. Add a `commit_solver` operation accepting either the full solver source or a
   unified diff tied to the current solver SHA256.
2. Keep host-owned `current`, `best`, and `verified` solver snapshots. Rank
   candidates lexicographically by training-verifier quality before considering
   source length, model tokens, or wall time.
3. Return only compact, mechanically derived verifier deltas after a failed
   commit. If all visible training demonstrations pass, escrow the verified
   solver, terminate model interaction, and execute the hidden test input only
   in the host-side sandbox.
4. Record a behavior-neutral state/action journal: visible task-state hash,
   solver hashes, verifier result, action, token counts, and elapsed time. Do
   not expose public solutions or evaluation labels to the policy.
5. Train first on successful compact programs and same-state action/patch
   preferences. Keep direct-program DPO as an auxiliary objective rather than
   preferring entire long trajectories. A later controller may select among
   `CONTINUE`, `COMMIT_NOW`, `REPAIR_BEST`, `ACCEPT`, and `ABORT` using only
   label-free state features.

Quality remains primary. Preference construction is ordered by marginal union
score, OpenCode score, full-task exactness, and executable coverage; tokens and
time break ties only after quality. This prevents a shorter but weaker policy
from winning the training objective. The first implementation pass must be
behavior-neutral: journal the existing harness and verify whether it already
escrows the best passing solver before changing prompts, tool semantics, or
termination behavior.

The recommended training order is compact exact-program SFT as a capability
warm start, then action-aligned advantage-weighted behavior cloning, then
same-state tool/patch DPO, then one student-visited-state refresh. Full-
trajectory DPO and online PPO/GRPO remain out of scope until this smaller
policy has a clean matched executable gate. Compact raw-code SFT must not be
described as action-aligned OpenCode training unless its assistant target is
wrapped in the exact production tool-call serialization and reverified.

## Operational sequence

- Treat the completed correctness-DPO generation gate as a clean negative:
  none of its adapters preserved solve@4 official score.
- Let the active equal-budget commit-now rescue gate finish naturally and
  independently audit official coverage, output tokens, and c8 wall time.
- Let the already queued compact-SFT sweep start only after the commit-rescue
  audit and server-restore markers release it; treat its loss as diagnostic.
- Use the replicated version-2 checkpoint selector. Do not reuse the DPO
  disjoint24 panel or promote a raw-code checkpoint without the exact matched
  OpenCode action-loop gate.
- Skip the rejected standalone brevity-DPO lane; use canonical compact targets
  only inside SFT.
- Instrument the existing OpenCode runner with a behavior-neutral journal and
  verified-solver escrow audit; then run a small matched tool-harness gate.
- Change the Kaggle notebook only after the fresh generation and tool-harness
  evidence improves expected official solves per hour without reducing total
  solve coverage.

## Behavior-neutral state/action journal

The first journal extractor is implemented and verified. It reconstructs the
saved OpenCode tool stream without changing prompts or rerunning generation,
deduplicates every task-specific `solver.py` state by SHA256, and runs the
immutable training-only verifier after each distinct state. The CLI does not
accept a solutions file, projects each challenge down to its supplied training
pairs, and never executes a test input. Task IDs are retained only for
provenance and task-level splitting; they are explicitly not policy features.

On the historical shortest-30 arm the current version-3 accounting journal
recovered:

- 299 completed tool actions;
- 294 complete model turns, including 87 turns with no completed tool action;
- 44 solver mutations and 74 task-specific solver states;
- 21/30 tasks that reached a complete training pass;
- 5,825,473 input and 2,005,908 output tokens, counted once per model turn;
- zero unsupported or unreplayed mutations.

Each transition binds the visible training-task hash, solver SHA before and
after, compact per-demonstration verifier vector, exact action hash, model-turn
token accounting, and observation hash. Full solver sources are stored once in
a content-addressed tree. This is suitable for task-disjoint same-state patch
preference construction, but it is not yet a training corpus: external test
outcomes must remain in a separate host-only join and all splits must be frozen
by task before selecting preferences.

Current accounting artifacts:

- builder: `scripts/build_opencode_state_action_journal.py`, SHA256
  `070055b3f36500a152ceeb87f9275a0e05d7634a1948c0d556071cd0a71d2052`;
- tests: `src/tests/test_build_opencode_state_action_journal.py` and
  `src/tests/test_analyze_opencode_state_action_journal_efficiency.py`; the
  combined journal, efficiency, brevity-canonicalization, SFT, AWBC, trainer,
  commit-rescue, and OpenCode protocol suite passes 138 tests with one skip;
- local output:
  `eval_out/qwen38_opencode_state_action_journal_shortest30_v3_20260902`;
- checksum-sealed archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_opencode_state_action_journal_shortest30_v3_20260902`;
- archive `SHA256SUMS` SHA256:
  `398299e9b6a1811f965b034d939edc740fc102e8b259146b00bd9a851ea03ef9`.

The archive filesystem is `fuseblk`, so its mode bits cannot prove immutability;
the verified checksum manifest is the integrity contract. The archive embeds
the exact builder, protocol, and harness sources used to derive the journal.

The first training projection is also prepared, but correctly classified as
chosen-only advantage-weighted behavior cloning rather than DPO. It remains
bound to the checksum-sealed version-2 journal from which it was constructed;
version 3 adds complete turn accounting but does not retroactively change that
frozen corpus. The historical stream contains 32 verifier-improving mutations
across 21 tasks, but no two alternate mutations from an identical
task-and-solver state; inventing a rejected action would make a same-state
preference claim false. The corpus therefore retains only improving full-source
`commit_solver` actions, weights them by training-verifier advantage, and
splits by task into 17 training and four validation tasks (24/8 examples).
Twenty-one examples are the transition that first reached a complete training
pass. Neither task IDs nor test inputs appear in model messages; task IDs remain
metadata solely for split and audit provenance.

AWBC artifacts:

- builder: `scripts/build_opencode_verifier_awbc_corpus.py`, SHA256
  `e4450d2cbb4b79df2462e389572006797414ca2e4aa26189cbd46d79f6b3e8f5`;
- local corpus:
  `eval_out/qwen38_opencode_verifier_awbc_shortest30_v1_20260902`;
- checksum-sealed archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_opencode_verifier_awbc_shortest30_v1_20260902`;
- archive `SHA256SUMS` SHA256:
  `8787e69e0b5db5deddc190d97c472864a940f65059efa10036eb71bb1269d1bf`.

This small selected corpus is a mechanism gate, not enough evidence to train a
production policy by itself. A later branched collection should deliberately
sample at most two alternate actions from the same pre-mutation state; only
then is same-state patch DPO well-defined. Any trained AWBC checkpoint still
must pass a task-disjoint executable generation gate and the matched OpenCode
solves-per-hour gate before notebook integration.

The checkpoint/hyperparameter gate is preregistered, but not queued, at
`docs/experiments/qwen38_opencode_verifier_awbc_checkpoint_plan_20260902.json`
(SHA256
`4bdf0c52e6812917cad43c5b96f97afd6b0a92ab44ff7f5dcc988919150205a8`).
Exact pinned-tokenizer accounting over all 32 examples is 2,268--5,409 total
tokens (median 3,333; assistant maximum 2,002), so an 8,192-token training cap
has measured rather than assumed headroom. The plan tests learning rates 1e-6,
5e-6, and 2e-5 at updates 4/8/16/32 with LoRA rank 8 and normalized verifier
advantage weights. It remains behind the live correctness-DPO generation gate.
The checkpoint trainer is
`scripts/train_qwen38_opencode_verifier_awbc_checkpoint_arm.py` (SHA256
`1b0677418d150abe45cf9b571d64a4f9b78ca59165d10b4cc6b3237acf3e6468`).
A CPU-only remote preflight passed against the exact staged corpus and model:
24/17 training examples/tasks, 8/4 validation examples/tasks, longest sequence
5,409 tokens with 2,002 assistant tokens, and `cuda_touched=false`. It created
no training output directory and left the active DPO service running. The
checksum-sealed receipt is archived at
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_verifier_awbc_preflight_20260902`
with `SHA256SUMS` SHA256
`390c7074751c24ad911cb5d20381dd003e527b3e9485d9237a5da134dbdfb3cd`.

## OpenCode token-efficiency diagnosis

The version-3 turn ledger makes the main cost center measurable without using
test inputs or solution labels. Across the same historical shortest-30 arm:

- 87/294 model turns completed no tool action, yet consumed 1,363,357 output
  tokens, 67.97% of all generated output;
- eight tasks never mutated `solver.py` and consumed 768,273 output tokens,
  38.30% of the total;
- output generated before the first solver mutation, including all output on
  never-write tasks, was 1,624,358 tokens, 80.98% of the total;
- output after the first complete training pass was only 38,349 tokens, 1.91%
  of the total;
- the median first mutation among tasks that ever wrote a solver was turn 5.

This changes the optimization priority. Verified-stop escrow remains a valid
small saving, but the larger opportunity is getting the model to commit a
candidate earlier. A blind abort at the existing six-turn boundary is not
safe: it would have discarded three tasks (`16de56c4`, `247ef758`, and
`97d7923e`) that first mutated during rescue and eventually passed every
visible training demonstration. At turn 6, only 18/21 eventual training-pass
tasks had made their first mutation; recall reached 20/21 at turn 7 and 21/21
at turn 8.

The next matched mechanism gate should therefore compare the current turn-6
no-write rescue trigger against an earlier **commit-now rescue**, while keeping
the same total stage bound. It must be selected only from training-verifier
timing, run test inputs only in the host sandbox after generation, retain
official task-macro/exact coverage, and target at least 20% lower tokens or
wall time. The previously rejected one-turn abort is not this experiment and
must not be repeated.

That matched gate is now frozen and dependency-queued behind the
correctness-DPO generation gate **and its controller-side audit**. It compares:

- control: interrupt a still-unchanged stub at turn 6, then allow eight rescue
  turns;
- candidate: interrupt a still-unchanged stub at turn 4, then allow ten rescue
  turns.

Both arms have the same 14-turn combined agent bound, the same 1,200+600 second
maximum stage budget, xhigh reasoning, 65K/32K context/output, c8, prompt-only
test inputs, isolated bubblewrap, host-side verified-solver escrow, and
training-pass stopping. Once `solver.py` changes, the unmodified-stub boundary
is disabled, so this is not an unconditional early abort. The eight-task panel
contains all three eventual training-pass tasks whose first mutation occurred
after turn 6 plus the five smallest visible tasks among the eight historical
never-write cases. Selection used only training-verifier timing and visible
challenge features, not query or test labels. Promotion requires no official
task-macro, exact-task, or query-hit loss, zero query errors, clean escrow, and
at least 20% lower output tokens or c8 wall time.

Queue artifacts:

- plan:
  `docs/experiments/qwen38_opencode_commit_rescue_gate8_plan_20260902.json`,
  SHA256
  `192e4a4dcf97289ae5028c5a141bb4dd6aa54dd8bd2d64d2f62fa01aa7364081`;
- panel:
  `docs/experiments/qwen38_opencode_commit_rescue_gate8_panel_20260902.json`,
  SHA256
  `90fbbea597c530f21c915a56d14b467a9e9bb0ae7c57c19b454d8028045c1f52`;
- queue receipt:
  `docs/experiments/qwen38_opencode_commit_rescue_gate8_queue_receipt_20260902.json`;
- remote bundle `SHA256SUMS` SHA256:
  `53e54da40cf60ee1a096987bce1bf9f7c4e0fa1dc7bf60bb4b36c04af91a9418`.

The first dependency waiter was started too early and caused the generation
gate's fail-closed ownership rejection described above. When that generation
attempt failed, the waiter exited on its dependency without launching either
OpenCode arm. Its failed dependency state is preserved remotely at
`/home/ubuntu/arc2026/eval_out/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902_failed_dependency1`
and locally at
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_commit_rescue_gate8_dependency_failed1_20260902`.
The local mirror's `SHA256SUMS` hash is
`35750a0a80e1dc2258a7cebbea2b50633677faa76c443d203749bc07132bae39`.

After the recovered generation gate created `HANDOFF_READY`, the corrected
successor waiter and its controller-side collector were restarted. The DPO
audit subsequently wrote `LOCAL_AUDIT_COMPLETE`, and the equal-budget
commit-rescue gate ran from 03:47:20 to 05:34:56 UTC. Both arms completed and
the independent host-side audit is checksum-sealed.

| Arm | Official top-2 | Exact tasks | Query hits | Error queries | Output tokens | c8 wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| turn 6 + rescue 8 control | 2.0/8 | 2 | 3/10 | 3 | 605,532 | 1,388.08s |
| turn 4 + rescue 10 candidate | 2.0/8 | 2 | 4/10 | 5 | 557,955 | 1,346.00s |

The candidate saved 7.86% output tokens and 3.03% c8 wall time, while aggregate
task time increased 1.96%. It tied official score and exact tasks and added one
query hit, but error queries increased from three to five. It therefore failed
both the zero-error quality gate and the required 20% efficiency threshold.
Decision: `NO_COMMIT_RESCUE_PROMOTION`. This mechanism may still inform an
action-policy corpus, but turn 4 is not a safe production cutoff.

The immutable archive is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_commit_rescue_gate8_c8_gh200b_20260902`.
Its `SHA256SUMS` verifies in place and has SHA256
`0aaf672ec5e08f528a04aba2066a12e3e9c87a1ec39d8c98823c4ee3f83ddd95`.
The collector's final remote-marker step initially failed because the launcher
had preserved rather than restarted vLLM; rerunning the collector verified the
existing archive and live exact model before writing `SERVER_RESTORED` and
`LOCAL_AUDIT_COMPLETE`. This was an audit-state repair, not a rerun.

Artifacts:

- analyzer: `scripts/analyze_opencode_state_action_journal_efficiency.py`,
  SHA256
  `2dfa866c3b64149c84f35b4a99f104d76508f125d37e239320ceb002404c57a7`;
- report:
  `eval_out/qwen38_opencode_state_action_efficiency_shortest30_v1_20260902/report.json`,
  SHA256
  `614cb7da29bd7352f4dc99060424ca7dd5215da6dd23cfac0f637a80e338befe`;
- checksum-sealed archive:
  `/media/jcole75/8T/arc2026-runs/qwen38_opencode_state_action_efficiency_shortest30_v1_20260902`;
- archive `SHA256SUMS` SHA256:
  `9c114476c37e903a0a7038081a0243e0608e509de494250bccf4ae8b6b75b425`.

The current verifier-AWBC v1 corpus is **not** exact OpenCode action alignment.
Its assistant target is a custom JSON envelope,
`{"action":"commit_solver","base_sha256":"...","solver_source":"..."}`,
whereas production Qwen/OpenCode emits a `write` tool call with arguments
`filePath=/workspace/solver.py` and `content=<source>` (and later `edit` calls).
The v1 corpus is label-safe and useful as a compact commit-policy mechanism
study, but it must remain unqueued. An action-aligned successor must use the
pinned Qwen chat template with the actual tool schema and assistant
`tool_calls`, verify the rendered `<tool_call>` serialization byte-for-byte,
and then pass the same fresh generation and matched OpenCode gates. Custom JSON
contract validity is not evidence that the production action loop improved.

That serialization-only successor is now built at
`eval_out/qwen38_opencode_write_tool_awbc_shortest30_v2_20260902`. It retains
only the 18 historically observed `write` actions that improved the
training-demonstration verifier state, spanning 18 tasks; 13 of those actions
first reached a full training pass. The task-disjoint split contains 14 train
and four validation tasks. Every assistant target is an OpenAI-compatible
`write` tool call with the observed OpenCode 1.18.21 argument names
`content` and `filePath`, and the builder verifies that the content hash equals
the journal after-state before accepting a row. The corpus contains no test
inputs or solution labels, and its in-place `SHA256SUMS` verifies. Manifest
SHA256: `815bb620de74fc11aeb1b0ae7092613024443500bb868181e263630f5c4bb267`.

This v2 corpus is **assistant-action serialization aligned**, not fully
production-context aligned: the state prompt is reconstructed from the
verifier journal rather than copied from the original complete multi-turn
OpenCode transcript. Its builder and focused old/new corpus tests pass seven
tests. It remains unqueued until the trainer renders and masks the exact pinned
Qwen tool-call template, token accounting passes, and a matched fresh
generation plus production OpenCode gate is preregistered. It is therefore a
better training input than v1, but not yet deployment evidence.

The intended production transfer is now narrowed further in
`docs/experiments/qwen38_opencode_write_tool_awbc_escalation_plan_v3_20260902.json`.
The adapter will not replace the full xhigh multi-turn policy. It proposes one
no-thinking native `write` action with a 4,096-token cap; the host accepts it
only if the exact tool contract is valid and the resulting deterministic
`transform(grid)` passes every supplied training demonstration. Failed
proposals start the unchanged base xhigh policy in a fresh workspace and
session, without proposal or verifier text in its context. This makes the
training data's actual alignment claim match the deployed action: a cheap
first proposal, not a complete solver trajectory.

The v2 sweep already varies both learning rate (`1e-6`, `5e-6`, `2e-5`) and
update count (4, 8, 16, 32); the high-learning-rate arm is an overfit probe.
Fourteen focused builder/trainer tests pass. The later operational gate must
count proposal plus fallback tokens and critical-path wall together, report
fallback rate and shared-success time, and must not claim deterministic replay
for OpenCode. Dynamic-LoRA serving is acceptable for functional selection, but
a final speed claim requires either a merged adapter or an explicit measured
backend-overhead decomposition.

## Verified-solver escrow and historical stop counterfactual

The existing harness already watched stable `solver.py` snapshots and could
privately validate them on the supplied training demonstrations. It did not,
however, retain the exact passing bytes as an authoritative host-owned
artifact. The protocol runner now writes a read-only host-fixture escrow for a
passing snapshot, records every attempted snapshot hash and verifier result,
and restores the escrow if the workspace changes between validation and full
process termination. This behavior is covered by the complete 70-test protocol
suite, including a simulated late write after validation.

The frozen September 1 notebook was also checked byte-for-byte. It has the
documented 65K context, 32K output, xhigh, 1,200-second stage, six-step
unchanged-stub cutoff, 600-second/eight-step no-write rescue, prompt-only test
delivery, four L4 workers, and a 600-second final buffer. Its
`STOP_ON_TRAINING_PASS` setting is false, so it does not use the earlier
training-verifier handoff.

A host-only counterfactual replay reconstructed every historical `solver.py`
mutation in the strongest shortest-30 arm and selected the first source that
passed only the visible training demonstrations. The selected source was then
executed on test inputs in the isolated host sandbox and scored afterward.
Results:

- current and counterfactual: 13.5/30 official, 12 exact tasks;
- 21/30 tasks reached a training-passing source;
- zero unsupported mutations in the replay;
- estimated aggregate task-time saving: 811.944 seconds (3.24%);
- conservative output-token saving: 38,349/2,005,908 (1.91%);
- c8 list-schedule wall reduction: 2.07%, projecting 3,902.806 seconds to
  3,821.962 seconds and 12.453 to 12.716 points/hour.

This supports a small live quality-preservation gate and likely enabling the
verified stop in the next candidate. The gain is real but too small to replace
the higher-upside RL/SFT work. The reproducible report is
`eval_out/qwen38_verified_stop_counterfactual_20260902/report.json`, SHA256
`166f2727505a223722cc68baf5f965ee53276dfb96129c94e816c8977aaaa708`.
Its checksum-sealed archive, including all 42 source event logs and exact
provenance, is
`/media/jcole75/8T/arc2026-runs/qwen38_verified_stop_counterfactual_20260902`;
the `SHA256SUMS` hash is
`92223b4c5c3c90b117f0df33216bc23356a769e4a8fd18fe3c04fead07ca8963`.
The live gate is preregistered, but deliberately not remotely queued, in
`docs/experiments/qwen38_verified_stop_live_gate4_plan_20260902.json`, SHA256
`8130de538a322315bbf80e45d7d64526f6c72fd844499e4ea116c6085acd8a24`.
It waits until the correctness generation gate is terminal, uses a biased
four-task quality-preservation panel, and requires the full 2.5/4 control score,
both exact tasks, zero query errors, clean escrow receipts, and at least a 3%
aggregate task-time or output-token reduction.

## Canonical compact-SFT transfer gate and wall-time interpretation

The canonical 29-task compact-program SFT sweep trained task-disjoint LoRA
checkpoints on 23 public-training tasks and reserved six public-training tasks
for development. The fresh-seed direct-code selection advanced only
`lr=1e-6`, step 4: across four development seeds it tied the frozen base at
3.0/6 pooled official points, increased executable responses from 21/24 to
24/24, and reduced completion tokens from 40,252 to 35,627 (11.49%). This was
a capability-screen result, not OpenCode or deployment evidence.

The subsequent task-disjoint matched OpenCode gate compared the frozen BF16
base with that one LoRA under the same c8, 65K/32K, xhigh, 1,200-second policy
in two counterbalanced fresh-session replicates. Host execution occurred only
after each model session froze, and no execution result or solution label was
returned to either model.

| Arm | Mean official | Pooled union | Exact/query hits | Error queries | Output tokens | Summed c8 wall | Pooled points/hour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 control | 3.5/8 | 4.0/8 | 4/8 | 9 | 443,207 | 1,647.71s | 8.739 |
| `lr=1e-6`, step 4 | 5.0/8 | 6.0/8 | 6/8 | 6 | 425,397 | 2,344.74s | 9.212 |

The raw summed-arm wall ratio, 1.423, is **not** an apples-to-apples latency
comparison. The candidate produced valid solvers on more tasks, while the
control frequently terminated early with an untouched stub or training-only
failure. More successful work can therefore increase arm wall while also
increasing useful throughput. On the six task-replicate cases solved exactly
by both arms, control task time summed to 3,076.73 seconds and candidate time
to 2,545.87 seconds: the candidate was 17.25% faster on shared successful work.
The candidate also delivered 5.41% more pooled points per wall-hour. Future
reports must show raw arm wall, shared-success task time, and points/hour
together; raw wall alone must not reject a higher-coverage arm.

The original preregistered gate rejected the candidate because its aggregate
task-time and raw-wall checks treated extra successful work as an efficiency
regression. That decision is retained as historical protocol output, but its
speed interpretation is superseded by the decomposition above. A separate
15-task/25-query historical holdout confirmation was frozen before generation
to test whether the coverage signal transfers. It is task-disjoint from the
29-task SFT corpus but is a previously used research panel, so it is
confirmatory rather than an unbiased score estimate. The confirmation runs
one fresh candidate arm followed by one fresh control arm and records backend
tokens, request completions, preemptions, GPU samples, per-task time, c8 wall,
shared-success time, official task-macro points, exact tasks, query hits, and
errors. No notebook promotion is allowed from this confirmation alone; a
positive result still requires NVARC-union evidence and a Kaggle-deployable
adapter/runtime path.

The first holdout-15 launch is infrastructure-invalid rather than negative
quality evidence. Its candidate arm hit the preregistered 2,640-second
whole-arm timeout after freezing 14/15 tasks and 23/25 query rows; the control
never started. The model server, sandbox, and protocol remained healthy, and
the exact production server was restored. The missing task was `2d0172a1`.
The partial root and `FAILED` marker are preserved. A fresh retry was
preregistered rather than reusing those outputs. It changes only the
whole-arm scheduling envelope to a 4,080-second deadline and 4,200-second
process timeout for both arms; task-local reasoning, stage/rescue limits,
models, panel, verifier, sandbox, and order remain identical. The retry plan
is
`docs/experiments/qwen38_canonical_sft_holdout15_confirm_retry1_plan_20260902.json`
(SHA256 `60d6b0fe86ad2861c38b25a8e0d3ec0fc4d720a8f0bedd44471e84302734fa5d`).

The retry is now terminal, independently scored, and checksum-sealed. Both
candidate and control completed all 15 tasks and 25 queries with clean
protocols, but each scored only `1.0/15` official top-1/top-2, one exact task
and one query hit, with 24 error queries. The sole exact task was
`8f215267`, shared by both arms; neither arm supplied a candidate-only exact
task or query hit. Candidate versus control was `507,526` versus `486,130`
output tokens (1.044x), `19,657.35` versus `12,871.94` summed task-seconds
(1.527x), and `3,574.21` versus `1,981.60` c8 wall-seconds (1.804x). Points
per wall-hour were `1.007` versus `1.817`. On the only shared exact task,
candidate took `1,101.34s` versus control `760.68s`. The resulting decision is
`DO_NOT_PROMOTE_COMPACT_SFT`; the compact-SFT coverage signal does not
transfer to this confirmation panel and is rejected for deployment. The
immutable audit is
`/media/jcole75/8T/arc2026-runs/qwen38_canonical_sft_holdout15_confirm_retry1_c8_gh200b_20260902`
(`AUDIT_COMPLETE`; `SHA256SUMS` file SHA256
`3380611e100ec11a563ae3ed17170e1b0e585d267f203d0b74a53ac39a2f0020`; local
collection receipt is adjacent). The panel was historically reused, so this
is a confirmation rather than an unbiased score estimate, but it is a clean
negative transfer result.

The terminal holdout audit released the pre-registered native write-tool AWBC
v2 successor through
`docs/experiments/qwen38_opencode_write_tool_awbc_v2_after_holdout15_retry1_queue_receipt_20260902.json`.
Its training sweep and Round-A native-write selector are now terminal and
independently archived. Round A compared the base plus all twelve checkpoints
on the frozen four-task validation split. Every arm scored `0.0/4` official,
zero exact tasks, zero query hits, and zero full-training-demonstration passes;
the selector retained no checkpoint. Most failures were malformed native write
actions (commonly assistant content accompanying the tool call), while the few
valid writes did not implement a verified transformation. The base was also
`0.0/4`, so this small panel cannot establish absolute model quality, but it
does establish that the current AWBC corpus/checkpoints supplied no transferable
advantage. Do not run Round B or promote an AWBC adapter. The immutable Round-A
archive is
`/media/jcole75/8T/arc2026-runs/qwen38_opencode_write_tool_awbc_checkpoint_selector_round_a_gh200b_20260902`;
its `SHA256SUMS` file hashes to
`fc114996d58bcbe3e55d7897fd91529dd81898b52b5b87dbc052e5f543b1720e`.

That negative result does not test full production-context action learning.
The failed v2 corpus reconstructed a short state prompt and taught an isolated
write call, while the production policy acts after a long multi-turn sequence
of reads, edits, shell results, verifier observations, and reasoning. The exact
capture archives now make a stronger, non-duplicate experiment possible.

The full-context AWBC v3 corpus combines 18 byte-identical training examples
from 15 tasks with five captured validation contexts from five disjoint ARC-2
evaluation tasks. Fifteen training rows and all five source validation rows end
in a full training-demonstration pass. The training rows retain their original
OpenCode 1.18.21 conversations and all nine production tools, but the actual
loss target is only the final native `write`/`edit` call and terminal boundary;
the long final reasoning is not supervised. The sealed validation bundle
removes every target response, target action, response hash, advantage weight,
and post-action verifier result before generation.

Exact action-only replay with the served Qwen3.8 tokenizer passes all 18
training rows. The longest training sequence is 35,957 tokens, the largest
action target is 1,234 tokens, total training context is 397,489 tokens, total
action loss is 13,014 tokens, and no sequence exceeds 65,536. The dedicated v3
trainer uses selective logit positions, one task-balanced epoch, LoRA r4, and a
single conservative `1e-6` arm checkpointed after updates 2/4/9. This replaces
the stale two-learning-rate 1/2/4/8 validation-loss design.

Checkpoint selection is now generation-based. Base and each checkpoint replay
the exact five target-free full contexts with paired seeds `20260902` and
`20260903`, xhigh thinking, 8,192 maximum completion tokens, and c8. The
generator accepts no solutions and executes nothing; it first freezes exact
request and response bytes. A separate scorer accepts no solutions, validates
those bytes against the sealed contexts, reconstructs only native
`write`/`edit` mutations, and runs the isolated verifier on training
demonstrations only. Test inputs are never executed and verifier feedback never
returns to a model. Selection requires at least 3/5 verifier-improving tasks,
2/5 full demonstration passes, no verifier regression, no validity or quality
regression versus base, and either 15% fewer completion tokens or one extra
full pass within 5% extra tokens. Cross-entropy is only a finite-loss
diagnostic, never the checkpoint selector.

The corpus-only trainer preflight passes without touching CUDA. Twenty-two
focused tests now cover immutable identities, action-only tokenization,
target-response removal, exact frozen request replay, native write/edit
reconstruction, a real Bubblewrap training-only scorer smoke, and an end-to-end
2/4/9 generation-selector fixture. Exact offline admission now replays all five
contexts through the pinned tokenizer after deep-copy normalization of tool
arguments. The longest prompt is task `31f7f899` at 22,364 tokens, leaving
34,980 tokens after the 8,192-token output allowance inside the 65,536-token
server context. A real eight-request mixed base/LoRA overlap test is also
required before validation generation. GPU launch remains explicitly
unauthorized while the GH200 is user-reserved.

Artifacts:

- corpus: `eval_out/qwen38_opencode_full_context_awbc_v3_corpus_20260902`;
- corpus `SHA256SUMS` SHA256:
  `42c93cade2321a9a93d98453aa2bf848f1617f88e097da959b0e01b63ea0b04a`;
- corpus identity SHA256:
  `74d9b4c447e90fa6273130b38fc7f34a5ce0e846c01bf19444909e71f0955839`;
- training-only action bundle:
  `eval_out/qwen38_opencode_full_context_action_bc_train18_v1_20260902`;
- training-only bundle `SHA256SUMS` SHA256:
  `d2359f7ea490d2fcff6784cf4803016d9fbeb79b2dd6aaf73842ada6da796d9b`;
- action-only tokenization audit SHA256:
  `752b4fe2a2dedb03b6422e27512f0b9e81b58c02feb8bf98a6bfbc799662da44`;
- target-free validation context bundle:
  `eval_out/qwen38_opencode_target_free_validation_context5_v1_20260902`;
- validation bundle `SHA256SUMS` SHA256:
  `bcf4ba7cf440f5efbf0bd597cd63a9c0f2713dcb463446733f3a6e87a2760ca8`;
- builder: `scripts/build_qwen38_opencode_full_context_awbc_v3_corpus.py`,
  SHA256 `a127649600c647bd4b908c673617a347e8da357e1f462dc33c43e324f3f78eac`;
- trainer:
  `scripts/train_qwen38_opencode_full_context_awbc_checkpoint_arm.py`,
  SHA256 `f188463ce70d1f5c37a7beeb44c54ea3bffb6310e021074b4f4a1edf286f9bea`;
- frozen-response generator:
  `scripts/run_qwen38_opencode_full_context_awbc_validation.py`, SHA256
  `fd5c6f06af563181c6135f298ede05534681ab0b49dd2a5e841bf597fd78334d`;
- training-only host scorer:
  `scripts/score_qwen38_opencode_full_context_awbc_validation.py`, SHA256
  `6f424f6e7abca606ebc17d45dfb4a34f07486976782e351e2ef69d5ccd432499`;
- preregistered plan:
  `docs/experiments/qwen38_opencode_full_context_awbc_v3_sweep_plan_20260902.json`,
  SHA256 `7e691e5d77cec9f962adb1bf73f11ddacd77565b09b5feae983301c05099cac9`;
- selector:
  `scripts/select_qwen38_opencode_full_context_awbc_v3_checkpoint.py`, SHA256
  `813865ba6e9c78e799777c366d5ccd31579345f7a52a5cbeed2a0fdba54873f3`;
- fail-closed remote launcher:
  `scripts/launch_gh200b_qwen38_full_context_awbc_v3_20260902.sh`, SHA256
  `bfcd67c5dcd5169ae3e508f6cfccb88eb907ffb5a83da470ad7257dd0d6ddd14`;
- remote systemd unit:
  `scripts/arc-gh200b-qwen38-full-context-awbc-v3-20260902.service`, SHA256
  `bf287ff727b98c2699bb1ebe9534d2ace03494cf081820836c2a362bbb66140b`;
- independently reproducible local bundle builder:
  `scripts/prepare_qwen38_full_context_awbc_v3_bundle_20260902.sh`, SHA256
  `e34402a105f1ee6c2c714c6af871f1607fea08788565cc5cc53939ca6ef2880c`;
- local remote-input bundle:
  `eval_out/qwen38_opencode_full_context_awbc_v3_remote_bundle_20260902`,
  whose `STAGE_SHA256SUMS` hashes to
  `f10305c2f3d356c5c3fa6925ce07a8038d014361ee0411c399cbfd28101a8242`;
- controller-only independent collector:
  `scripts/collect_audit_qwen38_full_context_awbc_v3_20260902.sh`, SHA256
  `17686f2147099a33b6d8fa0508d08579d41bb4398fc7c22ca9e61aeb8c81f375`;
- controller systemd unit:
  `scripts/arc-collect-qwen38-full-context-awbc-v3-20260902.service`, SHA256
  `49aeafeb699059607e542332f756ac98b9646124bd01a44e30ff00b1c82966d5`;
- focused tests: `src/tests/test_qwen38_opencode_full_context_awbc_v3.py`,
  SHA256 `d04b86ab8523259d31389f5a8fd30146fdb3e604b65dbb5e1bbe4579a5e5edda`;
- fresh development/confirmation panel:
  `docs/experiments/qwen38_opencode_full_context_awbc_v3_fresh_gate16_panel_20260902.json`,
  SHA256 `4c89fc978d50e2fae694db41a4d0ec76592055597a1ad07d1637daed854615ff`;
- frozen 73-task historical exclusion snapshot:
  `docs/experiments/qwen38_opencode_full_context_awbc_v3_fresh_gate_exclusions_20260902.txt`,
  SHA256 `c0a9123760310bdf16ade6e25a3898ec3c5e7261408f06e7bd1becb0cd5cb036`.

The next bounded training mechanism is this full-context action-only AWBC arm.
Its exact local transfer bundle, fail-closed launcher, production rollback,
served-model identity construction, mixed-model c8 admission, and
controller-only independent audit are prepared and reproducible. The bundle
deliberately contains neither `ownership.env` nor
`POST_RELEASE_OWNERSHIP.json`; both services require a fresh, short-lived,
hash-bound post-release ownership receipt and therefore cannot launch as
prepared while the GH200 is reserved. That receipt must name the exact
production container, container ID, image ID, model ID, zero running/waiting
requests, and the sole active ARC service, and is copied into the immutable run
archive. The atomic `commit_solver` gate remains a separate prepared harness
experiment. Neither is remotely staged or launched. Do not contact or reserve
that host until the user explicitly releases it and a fresh ownership check
passes.

## ARC-3 mechanism transfer for ARC-2 OpenCode

The useful transfer from the `ARC AGI 3 Research` strategy is architectural,
not task-content transfer. Whole-trajectory imitation is a poor objective when
many exploratory actions are reasonable and successful traces contain costly
detours. For ARC-2 OpenCode, the analogous learned problem is:

> Given the exact conversation, solver hash, training-verifier vector, and a
> small set of candidate native mutations, rank the next mutation, predict its
> verifier delta, and decide whether the host should continue or stop.

Execution, verification, best-solver escrow, and stopping remain deterministic
host operations. Query labels, test execution, NVARC correctness, and public
scores never enter the learned state or reward.

The prepared full-context action-only arm remains the first bounded test because
it asks whether exact productive-action supervision transfers at all. If it
fails, or if it improves validity without task-level productivity, the next data
collection should create genuine same-state alternatives rather than another
positive-only SFT sweep. Each comparison must share byte-identical context,
solver hash, verifier state, and remaining budget, then record two or more
candidate `write`/`edit` actions with host-only outcomes:

- verifier rank delta: full pass, exact demonstration pairs, then cell accuracy;
- executable/contract validity and whether `solver.py` actually changed;
- output tokens and source bytes;
- regression, no-op, and redundant-test indicators;
- deterministic continue-versus-stop target.

The training objective should combine pairwise mutation ranking with verifier-
delta and stop prediction. A chosen-versus-rejected preference loss is justified
only after these true counterfactual pairs exist; the current 18 productive
actions alone are not DPO evidence. Promotion still requires a task-disjoint
matched OpenCode gate and then frozen NVARC-union gains under four-worker
fixed-deadline replay.

## Current deployment decision

Keep the current NVARC93K plus visible-SJF OpenCode notebook unchanged. The
correctness-DPO generation gate is terminal and negative, so none of its
adapters should enter the notebook. Do not add LLaDA based on the
selected-panel gains: the disjoint SJF8 gate remained 0/8 before and after
TTT16. The turn-4 commit-rescue candidate is also rejected: it preserved 2.0/8
official score but increased error queries and saved only 7.86% tokens. Do not
add direct-program DPO or SFT adapters until they pass both fresh generation
and matched tool-harness gates. The compact SFT OpenCode signal failed its
15-task confirmation (`1.0/15` for both arms, with the candidate slower and
using more tokens), so it is rejected for deployment. Native write-tool AWBC
v2 also failed its Round-A transfer screen and has no selected checkpoint. The
atomic commit plus verified-solver-stop gate is now fully prepared offline, but
it remains unlaunched while GH200B is user-reserved. None of this changes the
deployment choice: preserve the scored-equivalent NVARC93K primary, allow
OpenCode only as a residual holes-only fallback when genuine time remains. The
canonical private/offline L4x4 notebook was explicitly pushed to
`jcole75/fork-of-93k-qwen-4b-final-l-64-128-noemb-lm-64e64c`; do not repush or
submit another version until a live gate produces reproducible quality or
efficiency evidence or the user explicitly authorizes it.
