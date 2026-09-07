# mdlARC NVARC-v2 checkpoint progression

This diagnostic follows the fixed GH200 `b192`, Normuon LR `4.15e-3`, 650-epoch
run on the private-ID NVARC-v2 mixture. The fixed holdout contains 30 unseen
tasks. Their query labels are absent from the challenge file; 30 new task
embedding rows are initialized from the pretrained-row mean. Scoring occurs
only after each submission is finalized. These holdout results are diagnostics,
not feedback used to change the continuing training recipe.

## Final conclusion

This is a **verified negative result for private-style unseen-task ARC**, not a
compute-matched refutation of the upstream mdlARC result. The authoritative
epoch-650 checkpoint scores **0/30 tasks and 0/50 queries exactly** under both
AIRV128 alone and 1,000-step task-local TTT plus AIRV128. TTT raises
query-weighted cell accuracy from 51.82% to 74.14%, but the input-copy control
already scores 72.38%. The endpoint gain over copying is therefore only 1.76
percentage points and does not constitute evidence of rule induction.

The strongest exact result anywhere on the checked curve is the epoch-400
full30 TTT1000 replay: one of 50 queries is exact, for 0.5/30 official task
credit. Epoch 500 reaches the strongest no-TTT AIRV128 cell score, 69.95%, but
returns to 0/30 exact after TTT. Epochs 600 and 650 regress sharply even as
epoch-average training loss falls to 0.0090 and 0.0032. More training at this
recipe is therefore contraindicated.

The most likely explanation is objective/protocol mismatch. Upstream mdlARC
trains the ARC-AGI-1 evaluation demonstrations and their persistent task-ID
rows throughout the main run. This experiment instead withholds every target
task, creates a fresh mean-initialized ID row, and asks support-only gradients
at test time to place that row at a representation which generalizes to the
query. Ordinary joint training never optimizes that initialize-adapt-generalize
procedure. With 8,557 persistent IDs, 45,354 mixture examples, 650 epochs, and
6.57 million ID-table parameters, the decreasing training loss is most
consistent with interpolation or memorization of known IDs.

The task-embedding-only control strengthens that conclusion. With an
independently tuned ID learning rate, updating only the fresh embedding reaches
74.24% cell accuracy versus 74.98% for full-weight TTT on the same first-ten
panel, yet neither solves a query exactly. Most of the apparent adaptation can
therefore be carried by the ID row without recovering a transferable task rule.
AIRV then aggregates correlated near-copy candidates; it cannot supply the
missing rule.

Batch 192 is an important secondary confound: it preserves example
presentations per epoch but makes roughly six times fewer backbone optimizer
updates than upstream batch 32, and the LR scaling is not update-equivalent.
ARC-AGI-2 is also harder than the upstream ARC-AGI-1 panel. These facts mean the
experiment does not establish that upstream mdlARC is irreproducible. They do
not rescue the tested private recipe, because no checked checkpoint produces
meaningful exact transfer and the transfer curve diverges from training loss.

**Deployment decision:** do not use this checkpoint and fresh-mean-ID recipe as
a standalone private-submission solver, and do not spend further compute merely
increasing TTT steps or AIRV views. The useful follow-ups are (1) an exact
batch-32 ARC-AGI-1 positive-control reproduction of the upstream transductive
protocol, and (2) an episodic/meta-trained variant that initializes a fresh ID,
adapts it on some support pairs, and applies an outer loss on a withheld pair.
Direct support-context conditioning is the simpler alternative. If augmentation
identity is modeled, it should remain a separate factor from the shared task ID.

## AIRV32 and short TTT curve

Macro values use best-attempt cell accuracy. TTT rows use the same fixed first
10 tasks at every checkpoint.

| Epoch | AIRV32 full30 exact | AIRV32 full30 macro | AIRV32 first10 macro | TTT100+AIRV32 first10 exact | TTT100 macro |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0/30 | 66.95% | 68.75% | 0/10 | 68.18% |
| 100 | 0/30 | 67.52% | 62.03% | 0/10 | 61.68% |
| 200 | 0/30 | 60.01% | 62.81% | 0/10 | 62.71% |
| 300 | 0/30 | 63.24% | 57.47% | 0/10 | **66.63%** |
| 400 | 0/30 | 51.37% | 56.99% | 0/10 | 57.32% |
| 500 | 0/30 | 63.43% | 63.30% | 0/10 | 60.63% |
| 600 | 0/30 | 46.13% | 46.84% | 0/10 | 46.04% |
| 650 | 0/30 | 56.88% | 45.62% | 0/10 | 45.69% |

Training loss declines monotonically across these checkpoints despite the noisy
low-view evaluation: epoch-average loss is approximately 0.0516, 0.0367,
0.0276, 0.0237, 0.0215, 0.0202, 0.0090, and 0.0032 at epochs 50, 100,
200, 300, 400, 500, 600, and 650. Although epoch 650 rebounds 10.75 points
from epoch 600 on the full AIRV32 panel, its fixed first-ten AIRV32 and TTT100
scores are the worst in the curve. The endpoint therefore does not reverse the
late-transfer regression.

## Higher-view controls

| Epoch | AIRV128 full30 exact | AIRV128 full30 macro | AIRV128 first10 macro |
| ---: | ---: | ---: | ---: |
| 300 | 0/30 | 63.11% | 60.88% |
| 400 | 0/30 | 61.55% | 61.14% |
| 500 | 0/30 | **69.95%** | **67.85%** |
| 550 | 0/30 | 66.14% | 68.04% |
| 600 | 0/30 | 51.76% | 51.81% |
| 650 | 0/30 | 50.80% | 49.13% |

At epoch 400, AIRV128 improves 13 tasks relative to AIRV32, leaves 14 unchanged,
and harms three slightly. It recovers multiple tasks from zero to roughly
80–92%, demonstrating that AIRV32 is too noisy for confident checkpoint
selection.

Epoch 500 is the strongest no-TTT checkpoint on both the full30 and fixed
first-ten AIRV128 views so far. Its verified evaluator used the task-scoped RNG
contract and completed in 317.97 seconds on the RTX 3090. The first-ten value
above is recomputed with the same authoritative query-weighted scorer as the
TTT runs; an earlier scratch calculation of 72.48% averaged task means and was
therefore not comparable.

Epoch 550 does not extend the no-TTT improvement: its full-panel score falls
3.81 percentage points from epoch 500. Its first-ten score rises by only 0.19
point, showing that the fixed prefix is not representative of the full-panel
regression.

## Epoch-400 long-TTT preview

The fixed first10 panel was also evaluated with 1,000 task-local full-weight
updates followed by AIRV128, matching the final planned horizon.

| Recipe | Exact | Macro best-attempt cell accuracy |
| --- | ---: | ---: |
| AIRV128, no TTT | 0/10 | 61.14% |
| TTT100 + AIRV32 | 0/10 | 57.32% |
| TTT1000 + AIRV128 | 0/10 | **74.63%** |

TTT1000 improves eight tasks, ties two, and harms none on cell accuracy. The
largest structural recovery is `409aa875`, which moves from 0% under AIRV128
and TTT100 to 95.31% with two valid decoded grids. `446ef5d2` rises from 39.57%
to 69.35%. No task is exact yet, so this is evidence that long TTT substantially
improves candidate quality, not yet evidence of an ARC score gain.

The TTT1000 run takes 1,010.56 seconds on the RTX 3090 for ten tasks. Every task
reloads the same checkpoint state, uses only its demonstrations, and trains via
the recorded padded-SDPA fallback because local flash-attn varlen kernels are
unavailable.

## Epoch-500 long-TTT checkpoint comparison

The same deterministic first-ten recipe is now independently verified at epoch
500. TTT1000 raises the query-weighted macro cell score from **67.85%** under
AIRV128 alone to **74.98%**, a gain of **+7.13 percentage points**. It improves
eight tasks, ties two, harms none, and remains 0/10 exact. Relative to the
epoch-400 TTT1000 result, epoch 500 is **+0.36 percentage point** on the same
fixed panel. The run took 1,008.24 seconds and its per-task RNG receipts cover
the exact seed sequence 42 through 51.

## Full30 replay and reproducibility audit

A separate epoch-400 full holdout30 TTT1000+AIRV128 run repeated the first-ten
prefix before continuing through the remaining tasks. Independent verification
finds **0.5/30 exact task credit** (one exact query among 50) and **77.08% macro
best-attempt cell accuracy**, versus 0/30 and 61.55% for AIRV128 alone. TTT
improves 24 tasks, ties five, and harms one by only 0.875 percentage point. The
macro gain is **+15.53 percentage points**.

The verifier checks the full score and artifacts, re-verifies the original
first-ten run, and emits per-task canonical output hashes plus exact, query-hit,
and macro-cell deltas.
CUDA execution is not assumed to be bit-exact: canonical candidate drift is
reported independently from score stability. This distinction keeps the recipe
repeatable for a private submission without silently claiming byte-identical GPU
outputs that the evidence does not support.

The first-ten prefix is canonically identical for 6/10 tasks; exact score and
query hits are stable and the macro difference is +0.410 percentage point. A
separate task-scoped-RNG two-replica probe then repeated task `221dfab4` twice
from the same checkpoint. Both finalized submission files have SHA256
`17958431c7acdf2482cce5bdf1c17a9e66c3266e17fecd3269c5d6ef7cfbbf52`:
byte identity, canonical identity, and independently scored identity all pass.

### Epoch-500 full30 replay

The epoch-500 full replay is independently verified at **0/30 exact** and
**74.82% macro best-attempt cell accuracy**. TTT1000 improves 23 tasks relative
to epoch-500 AIRV128, ties five, and harms two slightly; the query-weighted
macro gain is **+4.86 percentage points** over the 69.95% no-TTT baseline.

Epoch 500 does not beat epoch 400 on the full panel: it is **-0.5 exact task
credit** and **-2.26 percentage points macro**. The exact loss is concentrated
on `78332cb0`, where epoch 400 solves one of two queries and epoch 500 solves
neither. Across all 30 tasks, epoch 500 improves 12, ties nine, and harms nine
relative to epoch 400 TTT. Thus declining training loss and a slightly stronger
first-ten result do not imply monotonic ARC generalization.

The independently repeated first-ten prefix is canonically identical for 7/10
tasks. Exact score and query hits remain identical, while macro cell accuracy
changes by only -0.042 percentage point, within the verifier's one-point
tolerance. All 30 task receipts use the required seed sequence 42 through 71.

## Epoch-550 midpoint

The independently verified epoch-550 midpoint is **0/30 exact** and **66.14%**
macro cell accuracy under AIRV128. On the fixed first-ten panel, TTT1000 raises
the corresponding AIRV128 score from **68.04%** to **74.36%**, a gain of **+6.32
percentage points**; eight tasks improve, two tie, none are harmed, and no query
is exact. The task-local run took 1,054.78 seconds and records seeds 42 through
51.

This is not an improvement over earlier TTT checkpoints. On the identical
first-ten panel, epoch 550 is -0.27 point relative to epoch 400 and -0.62 point
relative to epoch 500. It improves only one task relative to epoch 500, ties
five, and harms four. The checkpoint curve therefore now contains two separate
late-training regressions: epoch-550 AIRV128 is worse than epoch 500 on the
full30, and epoch-550 TTT1000 is worse than both epoch 400 and 500 on first10.

### Epoch 600

Epoch 600 confirms and substantially deepens the regression. AIRV128 falls to
**0/30 exact and 51.76%**, down 14.38 points from epoch 550 and 18.20 points
from epoch 500. The cheap AIRV32 control agrees directionally at 46.13%, so the
drop is not an AIRV128 aggregation accident.

TTT1000 recovers the fixed first-ten panel from 51.81% to **69.07%**, a large
+17.26-point within-checkpoint gain, but remains 5.56 points below epoch 400,
5.91 below epoch 500, and 5.29 below epoch 550. It improves eight tasks over
the epoch-600 no-TTT baseline, ties one, harms one, and produces no exact query.
For `409aa875`, all 128 post-TTT decoded views are invalid and its cell score
falls to zero; earlier checkpoints produced valid candidates near 95% cell
accuracy. This identifies autoregressive syntax/termination degradation as one
specific component of the late-training failure.

### Epoch 650

The independently verified local endpoint remains collapsed at **0/30 exact
and 50.80%** under AIRV128, 0.96 point below epoch 600 and 19.15 points below
the epoch-500 peak. On the fixed first-ten panel, TTT1000 raises AIRV128 from
49.13% to **72.79%**, a +23.66-point within-checkpoint recovery. It improves
nine tasks, ties one, harms none, and restores `409aa875` from zero to 95.31%,
but still produces no exact query. Endpoint TTT is 3.72 points above epoch 600
yet remains 1.84, 2.19, and 1.57 points below epochs 400, 500, and 550,
respectively. The result reinforces that TTT can recover cell-level candidate
quality without recovering exact unseen-task rule induction.

## Authoritative GH200 endpoint

The endpoint recipe completed all 650 epochs in **48,525.99 training seconds
(13.48 h)** with physical batch 192, 154,050 optimizer steps, 82,165,248
parameters, and 55,840,686,080 peak allocated GPU bytes. The service had zero
restarts. Its final `model.pt` SHA256 is
`c74dfba579a181b47478554bbb1e9311dcaca0c2d4fbbf66a1d89d3da904d85d`.

The independently verified private-style evaluation is:

| Evaluation | Exact | Query hits | Query-weighted cell accuracy | Runtime |
| --- | ---: | ---: | ---: | ---: |
| AIRV128 | 0/30 | 0/50 | 51.82% | 1,045.75 s |
| TTT1000 + AIRV128 | 0/30 | 0/50 | **74.14%** | 2,105.02 s |

TTT improves 24 tasks, ties six, harms none, and gains 22.32 percentage points
over the endpoint baseline. Nevertheless, it remains only 1.76 points above
the 72.38% copy-input control and solves no query exactly. Thus the full
holdout30 endpoint agrees with the checkpoint diagnostics: task-local
adaptation substantially improves cell similarity but does not recover exact
unseen-task induction.

The verifier confirms zero overlap between the 30 holdout IDs and both the
training challenges and checkpoint task table, zero holdout support examples
seen in pretraining, zero test outputs in the challenge file, and all manifest
hashes. Its private-submission receipt omits the solution argument, appends one
fresh mean-pretrained embedding row per unseen task, reloads the frozen
checkpoint per task, and resets task RNG to seed 42 plus sorted task index.

## Task-embedding-only TTT scope and LR control

An exploratory epoch-500 first-ten control freezes the entire network except
`example_embedding.weight` (6,594,816 trainable parameters), while preserving
the same fresh mean-initialized row, 1,000 task-local steps, task-scoped seeds,
and AIRV128 evaluation. This panel had already been scored, so the comparison
is diagnostic and was not used to select the private-test recipe.

| TTT scope | AdamW LR | Exact | Query-weighted cell accuracy | Runtime |
| --- | ---: | ---: | ---: | ---: |
| Full model | `1e-4` | 0/10 | **74.98%** | 1,008.24 s |
| Task embedding only | `1e-4` | 0/10 | 64.02% | 465.78 s |
| Task embedding only | `1e-3` | 0/10 | 74.24% | **460.51 s** |

The independently tuned embedding-only LR recovers 10.22 percentage points
over the same-scope `1e-4` run and comes within 0.74 point of full-weight TTT,
while completing 2.19 times faster. Relative to the epoch-500 no-TTT first-ten
baseline of 67.85%, the `1e-3` control improves eight tasks, ties two, harms
none, and gains 6.40 points. It still produces no exact query. This shows that
most of the observed task-local adaptation can be carried by the ID table, but
does not show that the learned representation performs exact rule induction.

## Interpretation of the low exact score

The headline mdlARC result and this diagnostic are not the same protocol. The
upstream 44% result is on ARC-AGI-1 and trains the public evaluation tasks'
demonstrations, together with their persistent task-embedding rows, throughout
the 650-epoch run. This private-style ARC-AGI-2 holdout removes each target task
and all of its demonstrations from pretraining, appends a mean-initialized task
row, and exposes the demonstrations only during task-local TTT. Because the
query prompt contains only its input grid, the fresh task embedding must carry
the inferred transformation.

The full epoch-500 TTT score is also only modestly above a copy-input control.
On matched query-weighted aggregation, copying scores 72.38% versus 74.82% for
TTT1000, a gain of 2.44 percentage points. On task-macro aggregation the values
are 74.55% and 77.15%, respectively, a 2.61-point gain. Epoch 500 produces at
least one correctly shaped attempt on 43/50 queries, but none is exact and only
one query is within five changed cells of the target. High cell accuracy here
is therefore mostly evidence of sparse grid changes and shape prediction, not
rule induction.

Finally, this run uses batch 192 rather than the upstream batch 32. It preserves
the number of example presentations per epoch but makes about six times fewer
backbone optimizer updates, with a 2.5x rather than 6x LR increase. The low
training loss consequently demonstrates interpolation of known task IDs; it
does not establish transfer to a fresh ID. A faithful ARC-1 positive control
and a fresh-embedding TTT sweep with independently tuned ID-only stopping are
needed to distinguish upstream reproducibility from failure of the private-test
extension.

The completed GH200 final evaluation sorts the task panel and resets the
torch/CUDA RNG to `seed + sorted_task_index` before each checkpoint reload and
task-local adaptation. The result records that seed for every task, and the
final verifier confirms that no RNG receipt is missing or inconsistent.

### Holdout-protocol clarification and full-support audit

The AIRV-only holdout30 endpoint was run and scored before the later protocol
clarification that unseen holdout30 should be used only with support-pair TTT.
It is retained as immutable historical diagnostic evidence, but it is not a
permitted checkpoint-selection or hyperparameter-selection arm and should not
be repeated for a private submission. The authoritative holdout arm is the
fresh-ID, task-local TTT1000 plus AIRV128 run.

A new challenge-only audit verifies that this TTT arm is genuinely
full-support. For each task, `ttt_airv.py` constructs a `Subset` containing
every labeled training pair, sets the physical batch to the complete support
count, and performs one such complete-task update for each of 1,000 steps. All
30 task receipts match their challenge support counts: 94 original support
pairs and 94,000 support-pair presentations in total. The checkpoint resets
before every task, all 30 task IDs are newly appended, and no test output is
present in the challenge file. The supplementary receipt SHA-256 is
`02c98009c38805aeeed333ab716bbdf5d85463f9630314445f53da1d29172035`;
its independent verifier SHA-256 is
`8fa6b0a88b58b815a06f55d130e072a6b9f7d1b5c0c0a46386b8e02f8494eaee`.

## Receipts

- Holdout manifest SHA256: `958214525c6fe9cf9b1f63f3d5162b5cb39e84c345855dfe03fae66d012bf586`
- Epoch-300 AIRV128 verification: `25e6f4b5303bf967dedc69c5bb4aba9d1859b78d0abe746fe3cf4acd153ad31d`
- Epoch-400 AIRV128 verification: `541fc1ff0cce1a27c2c9e00015634e4fa5b529e33fae3b7d6e7acc76b651f69e`
- Epoch-400 TTT1000+AIRV128 verification: `22f9b1470b77599cc3648010ff6f670f22f006f52e0965d237f860bc6de8c9a7`
- Epoch-400 first10 TTT1000 submission: `9d60c4024a8a04b02dc3f43ea1b6e804c28e6ed4f2e6a43eaa8b14386b7deb0d`
- Epoch-400 full30 TTT1000 submission: `d8dce723c304816918d8d275471ddc6a4c8e668f92a87da32cc13f2bb06d88ca`
- Epoch-400 full30 verification: `37f14ac87e258acbd509349a86d38a88d42e51390e773264165bfbdf7cda7fca`
- Epoch-500 TTT1000 first10 submission: `a098de5e305f35f9a6b5910ff31605dd4bda95868a7ddb11d468bfc06035c1ea`
- Epoch-500 TTT1000 first10 verification: `803eb2f43dd65f7beb595ee8364ac3842895b7e9f04e6b13ca467561869fb843`
- Epoch-500 TTT1000 full30 submission: `55c5817e11641ab6d0af673b7bc7a4a8c26ae53f516dea62271aff32f867ce02`
- Epoch-500 TTT1000 full30 verification: `2b0c21dcc33e236fd43d7c8df70141fc61cc1723ef68835d7a009e94c0fee8eb`
- Epoch-550 checkpoint: `dda7c0a1b94c3a040ac3e2074880a93b5f9b5d4327aebd24c4c9bfa3f836af5f`
- Epoch-550 AIRV128 submission: `7bfcf48ee99204f54cb63ce2de22afb081c915b20a3f5c1cd10ae2c5b8273892`
- Epoch-550 AIRV128 verification: `7fe08242a3b1357be10fc6691027eef71c232aa3f7477ee62c4784981ba3c422`
- Epoch-550 TTT1000 first10 submission: `af9f4c37d1b6961038e738b2934631c9d6bfcc57c4e25c578599e05ab7fd722c`
- Epoch-550 TTT1000 first10 verification: `5cf00c77564a55c7eb86c8aee71ad032e683f7b563fbd66400c86a97652b66e7`
- Epoch-550 midpoint verification: `c13ada0b6df00d80dc50cfc75f2113bb78f5b6d46a9d9bd9dad14094537ec503`
- Epoch-600 checkpoint: `ef5f49ec197fa288d3794c858d1bd3fbcc7e1edcb418550e1398f2e04b373418`
- Epoch-600 AIRV128 submission: `8b25fe86af5783421b0bbe8bc8135f42844b237e929573d66b3859c3b7649244`
- Epoch-600 AIRV128 verification: `be9e56746293a38f48872f16ad8b7fbf3254ecf926472114842f9f335a3cb83a`
- Epoch-600 TTT1000 first10 submission: `da02d82a115d57952788d59499be6eceeeb5f878aa3efa729bb3eae42a1587d3`
- Epoch-600 TTT1000 first10 verification: `191d718a3bf61182e4d8c1dac5cf564b22263be3aeb6e283a8e3aa80f78386b9`
- Epoch-650 checkpoint: `275bc9dc4e856e062e8533f9b47e64d91e56e203dda2ad8629ce3160f40fe8be`
- Lightweight epoch-50 through epoch-650 summary: `ff74c3ade4edf47cbb766d69708d4fc819ada0debb176c28fd0d810251dc6544`
- Epoch-650 AIRV128 verification: `80ce6085bf29524af17242b2fb0b64cff0ba988234398edbb31724a35e0a3bb1`
- Epoch-650 TTT1000 first10 submission: `ad618eb2212914a6b249a953911cba006faff25cd0003433f6106742fc884755`
- Epoch-650 TTT1000 first10 verification: `aebb0a838d1ba04e1059c6d833b2b2b9fbefced2f72d98150c1d29f837b4e102`
- High-fidelity epoch-500/600/650 progression: `a2b59207a30c646053ad0f20f50a8e9d9500b3cc357ae81c04c8a054c8a38622`
- GH200 final AIRV128 submission: `ca39bc86c2fc67d1543f1f92d438653ba5b322484061132db1b47adfb02b2e60`
- GH200 final TTT1000 submission: `7fca6cfebe0c49ed922f61952aaf3f50dd86e7c03a988adb62f4add867f7d3c6`
- GH200 final verification: `f396ff81d00b34c01b0f568eefeda3878cbd3dd94672781cf05ebb6314275b01`
- GH200 concise report: `042c333b67ee2c52b50675798771db1410b2273ee677112216f35679dc8a23c1`
- Private-submission recipe: `f5c84344ab8b6ff7b833debae3280ea92122d0d42490810821f46c47d8cc8ec2`
- Verification completion marker: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- Task-embedding-only evaluator: `38bb5ea24f8b184c8c55077a49d4bc148fa48555ce8657be611a7af8c80e4c17`
- Task-embedding-only `1e-4` submission: `6a77fec4e7aa35f8040ae919c37a604f7aab3df602d9c7ced249206dd9096043`
- Task-embedding-only `1e-4` verification: `be5bd175140962b220e1869eca4ce6d1fe7302acda584f071c41116cbb53b222`
- Task-embedding-only `1e-3` submission: `f22bc7d280b43e4b8ef3988e82fa4e9e67bff06c403f30fd180d20963700c6ba`
- Task-embedding-only `1e-3` verification: `42b9fb858485532d2a6d35788186ea24468c9af17e1ee83299e43cde532644ec`
- Task-embedding-only verifier: `12b70864021f97cc3fe881eb991e8b8621d9d20d7baefb3e2ec84bc4ff431f71`
- Copy-input control verifier: `c4257e7c30e0d3ee42ac320b641768173a69c54bfeb59c93807809cf99b824ce`
- Copy-input control receipt: `0cf99441926452770c8a41df3842590207bc6b39cc33fb6803b588be0e19bb7f`
- Task-scoped-RNG replay verification: `7b1685c16b41b5bc0fcf3e96e42640529dc9231b188717124800bddd1164dd67`
- Padded-TTT patch: `37ad911f95098defbb10bda4432ebef79d74cda194e1a8d36070e66d6e92456c`
- Task-local RNG patch: `aa1dbd079d7c207947dff6b0dcd4ad70972787bdd4bb89b47c51a409d4e82a91`
- GH200 final evaluator after RNG patch: `9a85c4f225cb28de60871d52537389fcc17ea55125a74f03887b0ce99d68fa23`
- GH200 final verifier after RNG patch: `d8cc9d16c31863b1660c68b84013a05124543a2e871d30df1e432f0f616302a2`
- GH200 full-support TTT supplementary verification: `02c98009c38805aeeed333ab716bbdf5d85463f9630314445f53da1d29172035`
- GH200 full-support TTT supplementary verifier: `8fa6b0a88b58b815a06f55d130e072a6b9f7d1b5c0c0a46386b8e02f8494eaee`
- AIRV128/full-replay verifier with optional task-RNG enforcement: `26cd4dde21ddd35a532ce941220c5859cadf699f3d1e8521e9fa823f4a7fdf39`

The lightweight and high-fidelity local progressions are complete through
epoch 650. The GH200 endpoint remains authoritative for final AIRV128 and full
holdout30 TTT1000 results.
