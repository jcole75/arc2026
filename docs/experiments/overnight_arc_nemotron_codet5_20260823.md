# Overnight ARC-AGI-2 model and data investigation — 2026-08-23/24

## Scope and evidence boundary

This campaign used the fixed ARC-AGI-2 holdout-30 manifest in
`docs/experiments/overnight_arc2_first15_manifest_20260823.json`.  Challenges
and demonstrations were available to models; solutions were used only after
generation for scoring.  The first-three and first-five cohorts are strict
prefixes of the first 15 challenge keys.  Exact task/query solves, shape match,
and dense cell accuracy are reported separately.  Dense accuracy is diagnostic
partial credit, not an ARC solve or a Kaggle score.

The campaign was requested to continue through at least 05:30 CDT on
2026-08-24.  This document is updated from retained result artifacts, not from
terminal impressions.

## Compute disposition

| Device | Work performed | State/evidence |
| --- | --- | --- |
| GH200 `192.222.56.189` | Preserved and stopped only the authorized W2048 DRM training; served Nemotron Lightning NVFP4; ran progressively larger Lightning evaluations | W2048 checkpoint retained at step 1,700,000; Lightning server and per-arm JSON/logs retained on shared NFS |
| GH200 `192.222.50.245` | Left the pre-existing model-evaluation queue alone until it ended naturally; then served Qwen3.6-35B-A3B-FP8 and evaluated the same holdout prefix | Server and per-arm JSON/logs retained on shared NFS |
| Local RTX 3090 | CodeT5-small matched-budget experiments, public NVARC Qwen3-4B ARC-only TTT, Qwen3.5-4B LoRA feasibility work | Earlier arms completed; an Xid 79 at 01:45:38 CDT ended the final continuation, so no workstation reset was attempted |

The stopped W2048 run is recoverable from:

- run: `drm_w2048_full_mask_top2_selected_1600k_to3200k_lr4p5e6_to2e6_20260822`
- latest checkpoint: `/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_full_mask_top2_selected_1600k_to3200k_lr4p5e6_to2e6_20260822/step_1700000`
- progress: 1,700,000 / 3,200,000 steps
- checkpoint size: 1,240,701,479 bytes
- checkpoint SHA-256: `4cffa39b1f9e2ec8898ff9ed53e0a84a7f9b071178c98dfb040f918065049aed`

No unrelated GPU job, model server, checkpoint, or historical artifact was
removed.

## Fixed evaluation cohort

First three task IDs: `16b78196`, `16de56c4`, `221dfab4` (five test queries).

First five adds `247ef758`, `2d0172a1` (nine test queries total).

Challenge SHA-256:
`5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c`.
Solution SHA-256:
`ca0548b3aee390a1d4b3f5e668f3da58692adce64d23bf730bec30be3ee83c58`.

## CodeT5-small: matched local first-five experiments

Both arms used 3,000 total TTT steps and 32 AIRV samples per output.  Group 5
performed one 3,000-step task-group update; group 1 performed five 600-step
updates for the same total adaptation budget.

| Arm | Exact tasks | Exact queries | Dense top-1 | Dense top-2 | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| group 5, 3,000 steps | 0/5 | 0/9 | 0.637920 | 0.737792 | 272.5 s |
| group 1, 5 x 600 steps | 0/5 | 0/9 | 0.624112 | 0.756100 | 406.3 s |

Result roots:

- `/media/jcole75/8T/arc2026-runs/overnight_codet5_first5_20260823`
- `/media/jcole75/8T/arc2026-runs/overnight_codet5_first5_g1_20260823`

Interpretation: group 1 traded a 1.38-point dense top-1 decrease for a
1.83-point dense top-2 increase, but neither arm produced an exact solve.  This
is not evidence that CodeT5's short context can support the richer long-context
agent protocol.

## Public NVARC Qwen3-4B: ARC-only TTT

The public NVARC checkpoint is not a general-language Qwen model in this form.
Its vocabulary contains only 16 grid/role/special tokens; ordinary text is not
representable.  It was therefore used only for inference and per-puzzle ARC
TTT, never for NVIDIA prose/tool-trace SFT.

| Task | Queries | Shape matches | Exact | Mean best dense |
| --- | ---: | ---: | ---: | ---: |
| `16b78196`, one TTT epoch | 1 | 1 | 0 | 0.941111 |
| `16b78196`, two TTT epochs | 1 | 1 | 0 | 0.941111 |
| `16de56c4`, one TTT epoch | 2 | 1 | 0 | 0.494709 |
| `221dfab4`, one TTT epoch | 2 | 2 | 0 | 0.843289 |

The second epoch on `16b78196` reduced training loss from 0.0555 to 0.0333 but
left the generated grid and 0.941111 dense accuracy unchanged.  More TTT was
therefore not automatically translating into exact output.

Result roots are under `/media/jcole75/8T/arc2026-runs/overnight_nvarc_qwen4b_*_20260823`.

## Recovered prior Qwen 27B holdout evidence

The requested earlier comparison was not merely a plan: the retained
Qwen3.8-27B GGUF Nested-AIRV3 run covered all 30 holdout tasks / 50 queries.
With three outer views, xhigh reasoning, a 16,384 reasoning budget, 24,576
maximum tokens, Python/ARC tools, 12 tool rounds, and eight workers, it reached
3/50 exact queries, one completely solved task, and 6.67% official ARC
task-macro in 6.07 hours.  The exact queries were on `16de56c4`, `53fb4810`,
and `dd6b8c4b`; only `53fb4810` was a completely solved parent task.  The
authoritative register is
`docs/experiments/arc2_recent_model_results_register_20260820.md`, with the
retained run at
`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_27b_arc2_holdout30_nested_airv3.json`.

That is the most useful precedent for this night: it demonstrates that exact
holdout solves appeared only in a costly tool/AIRV pipeline, not a short direct
prompt.  It is not a matched model comparison with the current first-15 arms.
The same register also records Qwen3.5-27B rank-16/rank-32 LoRA gains on a
task-disjoint development split but 0/50 exact transfer to locked holdout30,
which is why the new 4B SFT work below is reported as a scale curve rather than
assumed generalization.

## Nemotron 3.5 Lightning NVFP4

Local model revision:
`e8f3c7c4de75ad84fe1bcef95d38eca76214480b`.  The served model has 30B total
parameters, 3B active parameters, 52 layers, native 1,048,576-token context,
and was evaluated through vLLM with a 131,072-token server ceiling.

### Budget/protocol ladder

| Protocol | Cohort | Budget | Result |
| --- | --- | ---: | --- |
| NVIDIA RL direct prompt, thinking off | first 3 / 5 queries | 8K | 0 exact; 5/5 parseable; best dense examples on `16de56c4` were 0.714286 and 0.841270 |
| NVIDIA RL direct prompt, thinking on | first 3 / 5 queries | 16K | 0 exact; all five exhausted 16K without an explicit final |
| NVIDIA RL direct prompt, thinking on | first 3 / 5 queries | 59K | 0 exact; all five exhausted 59K without a submission |
| NVIDIA RL direct prompt, thinking on | `16b78196` / 1 query | 120K | naturally finished at 84,146 completion tokens; returned 26x29 instead of 30x30; dense 0.595556; 0 exact |
| Stateful Qwen-style Python tools | first 3 / 5 queries | 4 x 24K | 0 exact; no committed submissions; repeated grid dumping dominated tool use |
| Public NVIDIA SFT tool schema, thinking on | first 3 / 5 queries | 4 x 24K | 0 exact; only one task invoked tools; other traces did not reach a tool/final |
| Public NVIDIA SFT tool schema, thinking off | first 3 / 5 queries | 6 x 24K | 0 exact; only one valid candidate, `16de56c4` query 1 at dense 0.841270 |
| NVIDIA RL direct prompt, thinking on | `16de56c4` / 2 queries | 120K each | 0 exact; query 0 ended naturally at 104,336 tokens with 9x20 output and dense 0.634921; query 1 exhausted 120,000 tokens, returned correct 9x21 shape, and repeated the earlier dense 0.841270 result |
| NVIDIA RL direct prompt, thinking off, 3 geometric views | first 5 / 9 queries / 27 rollouts | 16K per view | 0 exact, 0/9 winning shape matches, mean winning dense 0.427907; completed in 66.6 s |
| NVIDIA RL direct prompt, thinking on | `221dfab4` / 2 queries | 120K each | 0 exact, 0/2 shape matches, mean dense 0.162911; query 0 ended at 56,597 completion tokens with 2x28 output; query 1 ended at 96,318 with 27x30 output |
| NVIDIA RL direct prompt, thinking off, all 8 D4 views | first 15 / 24 queries / 192 rollouts | 16K per view | 0 exact, 9/24 winning shape matches, mean winning dense 0.562877; completed in 293.1 s |
| NVIDIA RL direct prompt, thinking off, all 8 D4 views, independent seed | first 15 / 24 queries / 192 rollouts | 32K per view | 0 exact, 7/24 winning shape matches, mean winning dense 0.637765; all candidates ended naturally far below the ceiling; completed in 275.1 s |
| NVIDIA RL direct prompt, thinking on, all 8 D4 views, independent seed | first 15 / 24 queries / 192 rollouts | 32K per view | 0 exact, 8/24 top-1 shape matches, mean dense top-1 0.492914 / top-2 0.611878; all 192 rollouts exhausted 32K, six yielded no valid final; completed in 7,695.5 s |

The larger-budget experiment answers the immediate budget concern: Lightning
was tested well beyond 8K/16K, including 59K and 120K ceilings.  Its failure
mode was not simply premature truncation.  At 59K it still failed to finalize;
at 120K one query ended naturally but had the wrong output geometry.  Tool
traces also showed protocol mismatch: the model often copied whole grids into
Python rather than defining a reusable `transform(grid)` function, causing
ragged-array and index errors.

The 16K and 32K breadth arms used independent sampling seeds, so their dense
difference is not attributable to budget.  In the 32K thinking-off arm every
candidate stopped naturally well below 32K; that arm tests sampling breadth,
not effective additional reasoning.  A 32K thinking-enabled D4 control was
therefore executed separately.  It made the distinction decisive: every one of
its 192 generations consumed 32,768 completion tokens, yet it remained 0/24
exact and reduced dense top-1 by 0.144851 and dense top-2 by 0.075161 relative
to the independent 32K thinking-off arm.  It took 7,695.5 seconds rather than
275.1 seconds, about 28 times as long.  Its traces typically ended mid-counting
or mid-rule-analysis; six did not contain any valid final grid.

Matched D4 diagnostics:

| Mode | Exact | Dense top-1 | Dense top-2 | Top-1 shape | Any top-2 shape | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| thinking off, 16K, seed `20260830` | 0/24 | 0.562877 | 0.699293 | 9/24 | 10/24 | 293.1 s |
| thinking off, 32K, seed `202608240041` | 0/24 | 0.637765 | 0.687039 | 7/24 | 9/24 | 275.1 s |
| thinking on, 32K, seed `202608240044` | 0/24 | 0.492914 | 0.611878 | 8/24 | 12/24 | 7,695.5 s |

The thinking-on arm's strongest diagnostic candidate was top-2 dense 0.920000
on `332f06d7`; its strongest top-1 candidate was 0.897436 on `3dc255db`.
Neither was exact.  The higher any-top-2 shape count does not offset the lower
dense accuracy or zero exact score.

Breadth was more useful than additional serial thinking for diagnostic partial
credit.  The eight-view arm reached dense 0.964844 on `409aa875` and 0.937778
on `53fb4810`, but neither was exact.  Even 192 first-15 rollouts therefore did
not produce one exact holdout query under this direct protocol.

Artifacts:

The complete Lightning evidence directory was mirrored from shared NFS to
`/media/jcole75/8T/arc2026-runs/nemotron35_lightning_overnight_20260824`
(109 files, 126 MiB at 2026-08-24 02:58 CDT).  The three first-15 result
SHA-256 values are `91288ad3c8588485161ff3b9ec2690d74d1b058c2fb2d44408c0f846d564b061`
for thinking-off 16K, `65d14fe8861740e2b330c455dea0b5e73017fea8672e5e7798f6ac06173f9371`
for thinking-off 32K, and
`892c3e262b28d572bef051b9593c774dee2be9de1e1ff2f71c868caa0e1425fc`
for thinking-on 32K.

- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/smoke3_20260823_2235_exactprompt_off.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/smoke3_20260823_2235_exactprompt_on.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/smoke3_20260823_2242_exactprompt_longthink59k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/one1_20260823_2254_exactprompt_longthink120k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/smoke3_20260823_2301_tools4_24k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/smoke3_20260823_2307_nemotron_sfttool4_24k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/smoke3_20260823_2316_nemotron_sfttool_off6_24k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/one_task_16de_20260823_2327_exactprompt_longthink120k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/first5_20260823_2338b_directoff_3views16k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/one_task_221d_20260823_2354_exactprompt_longthink120k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/first15_20260824_0003_directoff_d4_16k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/first15_20260824_0041_directoff_d4_32k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/nemotron35_lightning/first15_20260824_0044_directon_d4_32k.json`
  (20,028,943 bytes, SHA-256
  `892c3e262b28d572bef051b9593c774dee2be9de1e1ff2f71c868caa0e1425fc`)

## Qwen3.6-35B-A3B-FP8

Qwen3.6 has no official 4B release; the official Qwen3.6 sizes are 27B dense
and 35B-A3B MoE.  The smaller official 4B model is Qwen3.5-4B.  For the GH200
comparison, the downloaded Qwen3.6-35B-A3B-FP8 revision is
`95a723d08a9490559dae23d0cff1d9466213d989` (about 37.5 GB of weight shards),
served at 131,072 tokens with 35B total / 3B active parameters.

First-three direct 32K result: 0/3 exact tasks and 0/5 exact queries.  All five
queries exhausted 32,768 completion tokens without producing a parseable final
grid (377.9 seconds wall time with three workers).  A stateful-Python tool arm
was run next: four queries used eight tool calls and one used none, but none
committed a valid grid (0/5 exact, 259.7 seconds).  Finally, under NVIDIA's
public one-shot `arc_python_executor` schema with thinking disabled, all five
queries called tools; four still produced no candidate, while `221dfab4` query
1 produced the correct 30x30 shape at dense 0.784444.  This third arm was also
0/5 exact (201.6 seconds).  A direct, thinking-disabled, three-view breadth arm
over the first five tasks was also 0/9 exact; it produced 4/9 correctly shaped
winning candidates, mean winning dense 0.539715, and completed its 27 rollouts
in 250.7 seconds.  A matched 120K thinking-on arm on `16de56c4` was also 0/2
exact and 0/2 shape-matched: both outputs ended naturally as 7x21 rather than
9x21, at 48,774 and 61,532 completion tokens, with mean dense 0.476190.  Larger
serial-thinking budgets did not improve this task for Qwen3.6 either.

The full first-15, all-eight-D4, thinking-disabled breadth arm then completed
192 rollouts in 1,626.4 seconds.  It remained 0/24 exact, with 8/24 winning
shape matches and mean winning dense 0.589828.  Its strongest diagnostic
partials were `409aa875` at dense 0.964844 and `247ef758` query 1 at 0.902778.
Under this matched 16K breadth protocol Qwen3.6 therefore did not expose an
exact-solve advantage over Lightning (also zero exact); it was slightly higher
in mean dense than Lightning's 16K arm but had one fewer shape match.  These are
single-seed partial-credit diagnostics, not a model ranking.

Artifact:
`/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8/smoke3_20260823_2332_direct32k.json`.

Additional artifacts:

- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8/smoke3_20260823_2340_statefultools8x24k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8/smoke3_20260823_2345_nemotron_sfttool_off6x24k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8/first5_20260823_2356_directoff_3views16k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8/one_task_16de_20260824_0002_exactprompt_longthink120k.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/qwen36_35b_a3b_fp8/first15_20260824_0030_directoff_d4_16k.json`

## NVIDIA ARC datasets

All downloaded corpora and derived data live under
`/media/jcole75/8T/arc2026-datasets/nvidia`.

### RL corpus

The public RL corpus contains 10,000 training and 514 validation rows in each
transductive/Python variant.  Against the fixed holdout-30:

- training overlap by task ID: 0/30
- validation overlap by task ID: 30/30
- exact unaugmented original/direct validation rows: 16/30 in each applicable variant
- every first-15 validation task records `used_in: ["ultra_v3"]`

This is expected evaluation/validation inclusion, not evidence that holdout
answers were exposed to training.  Audit:
`docs/experiments/nemotron_rl_arc_holdout30_overlap_20260823.json`.

### SFT corpus

The four downloaded `small_*` configurations at pinned repository revision
`92837449e198007b76830b75508cc6946795cd11` total 60,055 rows and about
5.84 GB.  The repository also contains four larger configurations; these were
not needed for the bounded audit and are not included in the totals below:

| Configuration | Rows | Size |
| --- | ---: | ---: |
| no reasoning, no tools | 73 | 2.1 MB |
| reasoning, tools | 15,729 | 2.033 GB |
| reasoning, no tools | 43,980 | 3.802 GB |
| tools, no reasoning | 273 | 2.9 MB |

Audit results: 0 malformed rows, 0 prompt-parser failures, and 0 exact
unaugmented holdout-30 prompts.  This excludes direct string-level leakage but
does not exclude transformed or semantically related instances.  Audit:
`docs/experiments/nemotron_sft_arc_holdout30_audit_20260823.json`.

The 73-row no-reasoning/no-tools configuration was converted to Qwen chat JSONL
at:
`/media/jcole75/8T/arc2026-datasets/nvidia/Nemotron-SFT-ARC-AGI-v1/derived/qwen_small_no_reasoning_no_tools.jsonl`.
Output SHA-256:
`08442f7853e0e049d9849e88f5ee84d27d50a207062d0eb5d3aebab39df5adff`.

The public NVARC ARC-2-training augmentation subset was also downloaded and
stream-converted to unchanged-tokenizer Qwen chat format on the 8T disk:

- source Arrow: 300,320,304 bytes, SHA-256
  `73205ad686f15e80f47af8bd0eb921e23738411ab4542707cf53561f4814649d`
- rows seen/written/skipped: 155,904 / 155,904 / 0
- output gzip: 33,236,911 bytes, SHA-256
  `cc0dc5a4d7f18ca8395e07c121f0fd74b2a58110dec9e2abae63e7f7a351a9f9`
- output:
  `/media/jcole75/8T/arc2026-datasets/nvarc/arc2_training_nvarc_chat/arc2_training.jsonl.gz`

This is a training-only augmentation baseline, not a novel-puzzle corpus.

The Hugging Face dependency field currently links one third-party checkpoint,
`SousiOmine/Lumi-v2-llm-jp-4-8b`, as explicitly fine-tuned on the named public
SFT repository.  The public RL repository does not list an attached trained
model.  NVIDIA's collection description says its ARC data participates in the
broader Nano/Super/Ultra v3 post-training collection, but that collection-level
membership does not prove that every named repository was consumed by every
model.  The stronger model-specific evidence is the separate ARC-Ultra/gym
disclosure in the cards discussed below.

### Lightning-specific non-public ARC training

The official Lightning model card is more revealing than the two named public
repositories.  Its post-training data table separately lists an `ARC-AGI Gym
Environment` with an undisclosed example count, seeded from ARC-AGI-2, and
`Synthetic ARC-AGI Ultra Data` with 192,016 examples, seeded from ARC-AGI-2 and
the ARC dataset collection.  Neither entry is identified as the public
`Nemotron-SFT-ARC-AGI-v1` or `Nemotron-RL-ARC-AGI-v1` release.  This confirms
that the released Lightning checkpoint itself received NVIDIA ARC-AGI-2
post-training through at least one additional synthetic/gym pipeline.  The RL
validation metadata's `used_in: ["ultra_v3"]` label is compatible with that
lineage, but the card does not establish that the names denote exactly the
same corpus.

This materially strengthens the model-family hypothesis: an internal
Lightning checkpoint or smaller derivative trained from the same private
pipeline is plausible.  It still does not identify the competition model, and
the card reports no ARC benchmark score.  The local direct/tool evaluations
below also show that possessing the ARC-trained public checkpoint is not by
itself enough to reproduce the leaderboard result.

Nemotron 3 Ultra lists the same 192,016-example ARC corpus and ARC gym in its
own training table.  Ultra is 550B total / 55B active with a published minimum
of 8 H100s even for NVFP4, so the team's four-L4 disclosure rules out running
Ultra itself in the Kaggle submission.  Lightning is 30B total / 3B active and
inherits the same named ARC post-training sources; it or a still smaller
ARC-specialized derivative is therefore the much tighter NVIDIA-model
hypothesis.  This is a model-family/data-lineage deduction, not attribution.

The disclosed lineage is broader than two checkpoints.  NVIDIA's Ultra GenRM
card and its August 14 Labs teacher family also descend from the post-trained
Ultra recipe; the STEM teacher card explicitly repeats both the ARC gym and the
192,016-example ARC-Ultra corpus.  The public collection contains STEM,
instruction-following, competition-coding, chat, and general-reasoning teacher
checkpoints, each 550B total / 55B active.  These releases confirm reuse of the
ARC data across multiple NVIDIA derivatives, but their size excludes them from
the four-L4 submission.  Lightning's BF16/NVFP4/deployment variants are
representations of the same 30B/3B-active lineage rather than independent model
training evidence.  No public 4B Nemotron model card found in this audit claims
the ARC gym or ARC-Ultra corpus.

An even tighter size-envelope candidate is Nemotron 3 Nano 4B.  The official
FP8 checkpoint is 3.97B parameters, has a 262K context window, explicitly
supports GeForce RTX deployment, and was released on March 16.  NVARC's 2025
paper says the four-L4 / 12-hour Kaggle limit forced models of 4B parameters at
most.  Nano's public data card does not list ARC-AGI post-training, so the
released base model is not itself an ARC-trained explanation.  A private
Nano-size derivative trained on NVIDIA's later 192K ARC-Ultra corpus would,
however, match both the historical 4B design constraint and the observed
hardware envelope.  This is currently the strongest *size-and-lineage*
hypothesis, not evidence that the private model is Nano.

Nano's unchanged public tokenizer already encodes each grid digit `0`--`9` as
exactly one token and each newline as one token; a compact 30-cell row is 30
tokens.  It therefore has the right basic grid serialization efficiency even
without NVARC's 16-token vocabulary surgery.  The public model still carries a
131,072-token general vocabulary and lacks a disclosed ARC objective, so this
tokenization fact supports feasibility—not identity or performance.

The public FP8 checkpoint was pinned locally at Hugging Face revision
`3fe6dab75665a93884214ad4b1b95cf02717d081` under
`/media/jcole75/8T/arc2026-models/nemotron/NVIDIA-Nemotron-3-Nano-4B-FP8`
(5,284,571,962 bytes).  Its two weight shards have SHA-256
`a1f56594260896ffcf1c0d0c89da33ebff16dfa978b669fecfd073295ae789f3`
and `43dc7b2b59a04140e761020bce62c7307527a22fd5e1d55c44fd3b5f8f98a054`.
The checkpoint was also copied to shared NFS.  Because the local 3090 later
experienced an Xid 79, the public-base probe was queued on GH1 in both
reasoning modes after the active Lightning evaluation and synthetic-teacher
arm.  A CPU-side preflight loaded the pinned config and tokenizer under
Transformers 5.5.0, rendered both reasoning modes, and exposed an old Jinja
3.0.3 dependency before GPU takeover.  The isolated shared environment was
updated to Jinja 3.1.6 and the preflight then passed; the evaluator also uses
the model card's BF16 Transformers load path and an explicit EOS-as-pad fallback.

The FP8 checkpoint did **not** produce a valid Transformers evaluation.  Its
remote code requires `mamba-ssm`, and the native GH200/aarch64 extension first
had to be built from source.  NVIDIA says this code was tested with
Transformers 4.48.3, so Nano was then isolated in a dedicated 4.48.3
environment rather than downgrading the already proven Qwen environment.  The
public remote code also mismatches the hybrid-cache names and omits three cache
fields/method implementations.  The evaluator now installs a narrowly scoped
`nemotron_h` compatibility shim; this reduced a 64-token generation from 28.0
to 7.2 seconds and eliminated the uncached-generation warning.

That infrastructure success did not validate the FP8 loader.  Transformers
discarded every `input_scale` and `weight_scale` tensor and both the cached and
uncached probes immediately collapsed into repeated `A`/`E 6` tokens.  Those
runs are backend failures and are excluded from model-quality conclusions.
Rather than misreporting them as a negative Nano result, the official 7.5 GiB
BF16 parent was downloaded to shared NFS at
`/lambda/nfs/east-3/arc2026-drm/models/NVIDIA-Nemotron-3-Nano-4B-BF16`.
Its resolved Hugging Face revision is
`dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`; the single weight file has SHA-256
`55d4e2519456c4a9bddf596b0748d630e3b2ce6ff6f4c2b7ed3e07e2b00dad42`.

The BF16 checkpoint generated coherent text, confirming that the scale-loss
failure was specific to the FP8 Transformers path.  It still failed the
bounded direct ARC probe on `16b78196`:

| Nano BF16 mode | Prompt / completion | Parsed shape | Dense | Exact | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| thinking off, greedy | 4,758 / 2,048 tokens | 1x2,044 | 0.025556 | 0/1 | 70.2 s |
| thinking on, temperature 1.0 / top-p 0.95 | 4,758 / 2,048 tokens | 3x1 | 0.000000 | 0/1 | 54.1 s |

The greedy response emitted one unbroken row of zeros; the sampled reasoning
response misclassified the task as a cipher and ended in repeated question
marks.  Both exhausted the 2K ceiling without a valid 30x30 grid.  This small
negative test says that the unchanged public Nano base is not a zero-shot ARC
solver under this prompt.  It does not test the hypothesized private
ARC-specialized Nano-size derivative.  Retained result hashes are
`8fd5dfd2c88b9c26fcb51699c2b548d03808f82dec2e76ca0a5d8f9458739912`
(thinking off) and
`28d7409b35a2e3342efb0c79dd093d0d2621acc7aca4933e45208cccbdb64592`
(thinking on).  The 7,964,586,548-byte model directory is archived at
`/media/jcole75/8T/arc2026-models/nemotron/NVIDIA-Nemotron-3-Nano-4B-BF16`;
the local weight SHA matches NFS.  Fifteen result/environment files are also
mirrored under
`/media/jcole75/8T/arc2026-runs/nemotron3_nano4b_overnight_20260824`.

### Was the release accidental?

The evidence is strongly against an accidental release.  The repositories have
curated data cards, named configurations, checksums, explicit contamination
controls, reward descriptions, and staggered publication history.  NVIDIA also
describes these datasets and ARC training in the Lightning model card.  This is
consistent with an intentional open-data/model release program.  It does not
prove that NVIDIA has disclosed every private ARC-AGI-2 generator, task, or
internal checkpoint.

## Qwen3.5-4B public-SFT feasibility

Official base model:
`/media/jcole75/8T/arc2026-models/qwen35/Qwen3.5-4B`, revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

- An 8K 16-row selective-assistant-loss LoRA run trained three examples, then
  OOMed on the fourth (6.62 GiB additional allocation required on a 24 GB 3090).
- At 4K, only four rows in the 73-row slice fit; a four-row micro-SFT was
  completed as a pipeline/learnability check: 9,954 tokens, four optimizer
  steps, loss 1.5412 to 0.7493, 26.5 training seconds, and 11,610 MiB peak
  allocated memory.  This is not a performance experiment.
- A dry-run found eight sequential examples fitting at 6,144 tokens (mean
  4,350.6, maximum 6,118 tokens); a longest-first rank-16 LoRA arm was launched
  to test the practical 3090 context boundary.
- The 6K arm completed all eight examples: 34,805 tokens, eight optimizer
  steps, 118.7 training seconds, 20,014 MiB peak allocation.  Per-example
  losses are not directly comparable because every step uses a different
  puzzle.
- A closer NVARC-style arm was then launched on 128 reservoir-sampled rows from
  the 155,904-row ARC-2-training augmentation corpus.  Its dry run selected 128
  fitting rows (mean 1,763 tokens, maximum 5,684; four overlength rows rejected)
  for a rank-16, 6K LoRA.  It completed all 128 optimizer steps and 225,678
  labeled tokens in 597.4 training seconds (377.8 tokens/s), with 11,952 MiB
  peak allocation.  The adapter is 84,972,248 bytes and is retained at
  `/media/jcole75/8T/arc2026-models/qwen35/Qwen3.5-4B-NVARC-ARC2-Aug128-LoRA-6K-20260823`.
  Because per-row lengths and targets differ, the observed losses are training
  telemetry rather than a monotonic learning curve.

Matched greedy first-three evaluation (five queries, 8,192-token context and
1,024-token generation ceiling) showed a large but non-exact gain:

| Model | Exact queries | Shape matches | Mean dense |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B base | 0/5 | 0/5 | 0.054124 |
| 128-row ARC-2-augmentation LoRA | 0/5 | 4/5 | 0.744694 |
| 128+512-row continuation LoRA | 0/5 | 4/5 | 0.764585 |

The adapter reached dense 0.719577 and 0.841270 on the two `16de56c4`
queries, 0.590400 on `221dfab4` query 0, and 0.727778 on `16b78196`, but still
had no exact query.  Because the matched transfer was substantial, a
lower-learning-rate continuation on 512 independently reservoir-sampled
augmentation rows was launched.  The seed differs from the 128-row run, but
the original summaries did not retain every selected row index.  Deterministic
dry-run reconstruction with the same tokenizer, corpus, limits, and seeds
found one repeated row (`32406`): the nominal 128+512 schedule therefore used
639 unique rows.  Both reconstructed index manifests are retained under
`/media/jcole75/8T/arc2026-runs/qwen35_row_lineage_20260824`.  This remains a
training-only ARC-2 corpus with no holdout answers.

The continuation completed all 512 optimizer steps: 807,040 labeled tokens in
2,111.0 training seconds (382.3 tokens/s), with 12,802 MiB peak allocation and
finite trainable weights.  Its retained adapter is
`/media/jcole75/8T/arc2026-models/qwen35/Qwen3.5-4B-NVARC-ARC2-Aug128plus512-LoRA-6K-20260824`.
The adapter weight file has SHA-256
`938bd754a5f6111185e86b89446e1fde47687ff94b51eed9f2959b1b5cad5ad1`;
the staged NFS copy matches exactly.
A matched first-three evaluation was launched before deciding whether to scale
the continuation further.  It improved mean dense to 0.764585 while retaining
4/5 shape matches, although it still solved no query exactly.  Per-query dense
was 0.727778 (`16b78196`), 0.677249/0.851852 (`16de56c4`), and
0.721600/0.844444 (`221dfab4`).  On that evidence, a further 1,536-row
continuation at learning rate `1e-5` was launched from the retained 512-row
adapter; the new summary format records all selected row indices.

That final local continuation reached item 128/1,536 (last reported loss
0.1017 and 302.7 tokens/s), then stopped emitting telemetry.  The kernel
  recorded NVIDIA Xid 79 at 01:45:38 CDT: the RTX 3090 had fallen off the PCIe
bus.  The process was blocked and no valid continuation adapter or training
summary had been written, so only the failed log was retained at
`/media/jcole75/8T/arc2026-runs/qwen35_4b_arc2_aug128plus512plus1536_6k_20260824/train.log`.
The dependent evaluator was canceled.  No reboot, PCI reset, or driver reset
was attempted; the known-good 128+512 adapter remains intact.
Structured incident record:
`docs/experiments/local3090_xid79_20260824.json`.

The workstation later rebooted abruptly: the previous boot's last journal
entry was 05:13:38 CDT and the new boot began at 05:14:54.  There is no clean
shutdown record, and the new kernel reported that FAT volume `sdd1` had not
been properly unmounted.  At 05:29, `nvidia-smi` could not communicate with
the NVIDIA driver.  This establishes a severe workstation crash after the
earlier Xid 79, but not its cause; the retained journal does not prove that the
GPU event caused the reboot.  No `fsck`, driver reload, PCI reset, local GPU
restart, or other recovery mutation was attempted after the reboot.

The same base model and public corpus were staged on shared NFS for a native
BF16 GH200 path with a 16,384-token training ceiling.  A one-row base smoke
completed 2,200 labeled-context tokens in 5.54 training seconds (397.0
tokens/s) with 11,603 MiB peak allocation and finite weights.  The first
attempt to initialize plain Transformers/PEFT from the Unsloth adapter exposed
a silent prefix incompatibility (`language_model.layers` versus `layers`): all
256 adapter tensors were initially unexpected, so that nominal long run was
stopped after one step and is excluded.  The loader now remaps the two Qwen3.5
prefix conventions and treats any remaining unexpected adapter key as fatal.
On the exact same row, the corrected load reported zero unexpected keys and
reduced the pre-update loss from 0.07349 for base to 0.03033 for the retained
128+512 adapter, confirming that the continuation state—not random LoRA
initialization—was loaded.  A separate DRM evaluator then claimed that GH200;
our process yielded immediately.  A passive watcher waits for that entire
owner session plus three consecutive idle-GPU checks before launching a
512-row, 16K-ceiling public-augmentation continuation and matched first-three
evaluation.

On GH1, the Mamba/Nano dependency work had added packages to the existing Qwen
environment, so the synthetic continuation was not launched blindly.  A
one-row preflight loaded the known-good 128+512 adapter with zero unexpected
keys, took one finite optimizer step on a 518-token synthetic row in 3.34
seconds, and verified finite trainable weights.  A matched teacher-source
ablation then started from the same retained adapter: 512 reservoir-sampled
2K rows from the Qwen-program corpus followed by 512 from the Lightning-program
corpus, each with rank-16 LoRA, `5e-6`, seed `20260824`, and a first-three
evaluation.  This bounded design can finish useful evidence sooner than an
unmatched full-2,520-row continuation.  Its reproducible driver is
`scripts/run_gh200_qwen35_sdg_teacher_ablation_20260824.sh`.  No owner process
was preempted by either GH200 queue.

The Qwen-program arm completed 512 optimizer steps over 325,638 tokens in
1,201.6 training seconds (271.0 tokens/s), using 9,455 MiB peak allocation.
Its selected rows ranged from 324 to 1,326 tokens (mean 636.0).  The adapter
weight SHA-256 is
`9d36f7095d0a16ef0996cfd7066454cb1a30750c5e03ee152ad630a2c56c51b6`.
On the fixed first-three evaluation it reached 0/5 exact, 3/5 shape matches,
and mean dense 0.748936.  Relative to its exact starting adapter this is
`-0.015649` dense and one fewer shape match; the Qwen-generated 512-row arm is
therefore not promoted.  Its evaluation SHA-256 is
`b0cb95c6a1e1af0168a78f6ade19578efacc997519fdb27dd12db45593df2c32`.
Because that result could reflect an overly aggressive continuation rate as
well as poor synthetic targets, a second matched pair was queued at `1e-6`.
Both low-rate arms again start independently from the retained public-
augmentation adapter; neither inherits weights from either `5e-6` arm.

The matched Lightning-program arm completed 512 optimizer steps over 298,866
tokens in 1,168.4 training seconds (255.8 tokens/s), using 11,424 MiB peak
allocation.  It scored 0/5 exact, 5/5 shape matches, and 0.754182 mean dense.
That is 0.005247 denser and two shape matches better than the Qwen-program arm,
but still 0.010403 below the unchanged starting adapter and without an exact
solve, so it is also not promoted.  Its adapter and evaluation SHA-256 values
are `fa87a4c9de3f5340682f270229a0d39fbff9395fe7f914218785dead329c3d29`
and `bd44a3e78ffb135a539b2daf15ff829106d7758a6e14e58f4806d0ac01f40ffe`.
Both `5e-6` adapters and the complete run tree were checksum-verified after
copying to `/media/jcole75/8T/arc2026-models/qwen35` and
`/media/jcole75/8T/arc2026-runs/qwen35_sdg_teacher_ablation_overnight_20260824/5e-6`.

At `1e-6`, the Qwen-program arm completed the same 512 rows / 325,638 tokens
in 1,146.0 training seconds (284.1 tokens/s) with 9,455 MiB peak allocation.
It reached 0/5 exact, 4/5 shape matches, and 0.753824 dense: an improvement of
0.004888 dense and one shape match over the `5e-6` Qwen arm, but still 0.010761
below the unchanged starting adapter with no exact solve.  Lowering the rate
reduced but did not remove the regression.  The adapter and evaluation hashes
are `61f4194c5619bfc07793955f3fadce31e02a3752fc95058458b892b3e1b28fe9`
and `fdb288a517c1c25c93cd1fdcdba9b37223d65cac64fafe3764aec868eec82d49`.

The `1e-6` Lightning-program arm completed 512 rows / 298,866 tokens in
1,082.2 training seconds (276.2 tokens/s) with 11,424 MiB peak allocation.
It scored 0/5 exact, 4/5 shape matches, and 0.752766 dense.  That is 0.001417
below its `5e-6` counterpart with one fewer shape match, and 0.011819 below the
unchanged start.  Its adapter and evaluation hashes are
`50bcc9df37c0375e31378e0d82b80b2086dde6dd4dd1203a2627784ceee2c7e1`
and `acc8b464de82c7eea8c465693ce3762a07a38f14c1ad2ead357744533f8caa28`.
Thus neither teacher nor either learning rate produced an exact solve or beat
the starting adapter; none of the four synthetic continuation arms is
promotable from this pilot.

Matched first-three comparison:

| Adapter | Extra rows | Exact | Shape | Mean dense |
| --- | ---: | ---: | ---: | ---: |
| retained public-augmentation start | 0 | 0/5 | 4/5 | 0.764585 |
| Qwen-program synthetic | 512 | 0/5 | 3/5 | 0.748936 |
| Lightning-program synthetic | 512 | 0/5 | 5/5 | 0.754182 |
| Qwen-program synthetic, `1e-6` | 512 | 0/5 | 4/5 | 0.753824 |
| Lightning-program synthetic, `1e-6` | 512 | 0/5 | 4/5 | 0.752766 |

## Synthetic-data reconstruction probe

The complete public NVARC SDG recipe and a leakage-aware pilot design are in
`docs/experiments/arc2_synthetic_dataset_replication_plan_20260824.md`.
Repository commit `846d0198efa752534594e321fc3289fc0a06c657` was pinned under
`/media/jcole75/8T/arc2026-research/NVARC`.

The first 20 ARC-2 training tasks were sent to both teachers with the same
five-section summary prompt and thinking disabled:

| Teacher | Schema valid | Completion tokens | Request time |
| --- | ---: | ---: | ---: |
| Nemotron Lightning | 14/20 | 10,351 total / 517.6 mean | 34.3 s total / 1.72 s mean |
| Qwen3.6-35B-A3B | 19/20 | 35,361 total / 1,768.1 mean | 157.7 s total / 7.89 s mean |

Lightning most often omitted `puzzle_concepts` (6/20); Qwen omitted
`solution_steps` once.  On the manually inspected task `00576224`:

| Teacher | Schema valid | Semantic result |
| --- | --- | --- |
| Nemotron Lightning | yes, 455 completion tokens, 1.46 s | wrong: described a 2x2 to 4x4 rule although every target is 6x6 |
| Qwen3.6-35B-A3B | yes, 576 completion tokens, 2.58 s | correct: tile the two rows three times, stack original / horizontal mirror / original to form 6x6 |

The 20-task schema comparison is still not a semantic teacher benchmark.  The
manual example demonstrates the promotion gate: XML/schema checks accepted
both summaries, while executable program generation and example verification
would reject Lightning's.  Cross-program consensus—not teacher confidence—must
define generated labels.

That gate was then implemented as a bounded end-to-end pilot.  Generated code
ran inside bubblewrap with no network, a minimal read-only filesystem,
restricted imports/builtins, CPU/address-space/file/process limits, and an
outer timeout.  On `00576224`:

| Summary / program teacher | Input programs | Runnable output programs | Programs exact on every known pair | 30-grid consensus | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.6 summary / Qwen3.6 programs | 2/2 valid | 12/12 | 12/12 | 12/12 programs agree on all 30 | accepted |
| Lightning summary / Lightning programs | 1/2 valid | 11/12 | 0/12 | no usable programs | rejected |
| Qwen3.6 summary / Lightning programs | 1/2 valid | 11/12 | 11/12 | 11/11 usable programs agree on all 30 | accepted |

The accepted Qwen input programs each generated 30 unique 2x2 grids.  The 12
independently sampled output programs had 12 distinct code hashes, reproduced
every original training and test pair exactly, and unanimously generated the
same 6x6 output for all 30 new inputs.  The retained 710,419-byte record has
SHA-256 `4a56e7b8264c76d6bfefb57bb99ae41c35a9d73dc2817a793938d9d66dd89911`.
This is a working same-concept synthetic-pair pilot, not yet a compositional
novel-puzzle corpus.  Lightning's rejection shows why prose/schema acceptance
alone would have admitted bad synthetic labels.  Lightning's success when
conditioned on the correct Qwen summary isolates the earlier failure to the
upstream semantic description on this task, rather than to Lightning's ability
to write executable input/output programs.  The mixed-teacher accepted record
has SHA-256
`96870b5c5d503e3a00e3fbb60e2e7ce5e710a89e6ca839726f2604141a161cb5`.

The Qwen same-concept pipeline was then applied to all 20 summary tasks.  Four
tasks (`00576224`, `007bbfb7`, `05269061`, and `070dd51e`) passed the complete
known-pair plus consensus gate, yielding 120 retained generated pairs.  Across
all 20 tasks, 10/40 input-program attempts produced 30 unique valid grids; 96
output programs were sampled for those surviving inputs, 81 ran successfully,
and 46 reproduced every known pair exactly.  The remaining tasks were rejected
at the input-program, execution, known-pair semantic, or consensus gate.  This
20% pilot yield is qualitatively consistent with why NVARC generated programs
at much larger scale before filtering, but it must not be extrapolated as a
production yield estimate from only 20 easy-prefix tasks.

As a matched cross-teacher check, Lightning was then given the same 20 Qwen
summaries.  It accepted two tasks (`00576224` and `007bbfb7`), yielding 60
retained pairs.  Across the 20 tasks, 10/40 input-program attempts were valid;
108 output programs were sampled, 56 ran successfully, and 28 reproduced every
known pair exactly.  Thus the better semantic summaries helped Lightning, but
Qwen still converted twice as many tasks (4/20 versus 2/20) under the current
program-synthesis prompt and consensus threshold.  The comparison is paired at
the summary/task level, not compute-matched: each teacher's sampled program
length and latency differ.  Lightning's 60 retained pairs also had zero exact
or joint-D4/black-preserving-color collisions with the 144 fixed holdout-30
pairs under the same limited identity audit.

All 120 accepted generated pairs were then compared with the 144 fixed
holdout-30 train/test pairs.  There were zero exact collisions and zero
collisions after applying the same joint D4 view to input/output and
first-occurrence color relabeling with color 0 preserved.  This excludes only
exact/D4/color identity, not semantic similarity.  Audit:
`docs/experiments/qwen36_sdg_first20_holdout30_collision_audit_20260824.json`.

A genuinely compositional pilot then mixed four pairs of the four accepted
Qwen summaries and deliberately disabled the original-demo exactness gate,
because the mixed concept has no ground-truth examples.  It retained only
execution and independent-program consensus, using the public NVARC-style
thresholds of majority at least 8, at least 12 accepted pairs, and at least
four globally consistent programs.  Three of four mixes passed: two retained
30/30 pairs with 12/12 agreeing programs, and the third retained 17/30 pairs
with five globally consistent programs.  Across the four cases, 13/16 input
programs were valid and 40/48 output programs ran; 77 raw pairs passed.

The failed mix had only five runnable output programs, so neither the strict
gate nor a diagnostic 6-majority/3-global rescore accepted any pair.  This is
evidence that the public 20-output-program sampling budget is safer than the
12-program pilot budget for lower-runnability concepts.

The 77 raw mixed pairs had zero exact or joint-D4/color collisions against all
4,308 ARC-2 training pairs, all 144 fixed holdout-30 pairs, and the 180
accepted same-concept Qwen/Lightning pairs.  Ten pairs inside one mixed puzzle
were mutually equivalent under joint D4 plus black-preserving color relabeling,
however.  Canonical packaging removed those, leaving 67 unique pairs at
`/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix4_20260824/pairs.canonical_unique.jsonl`
(SHA-256 `d7c6ce838b2c2f519a529967417ed87d75037fa05215040fd6b8da65da475409`).
These are executable, consensus-filtered *candidates*, not human-verified novel
ARC tasks; semantic near-duplication is still possible.

The Qwen program budget was then raised from 12 to the public-recipe value of
20 and expanded to all six unordered pairs of the four surviving summaries.
Five of six concepts passed, each with 30 retained raw pairs; 20/24 input
programs were valid and 99/120 output programs ran.  Four accepted concepts
had 20/20 globally consistent output programs and the fifth had 18/19; the
remaining concept had four valid input generators but zero runnable output
programs, so extra sampling correctly failed to rescue it.  The resulting 150
raw pairs reduced to 106 internal canonical uniques after removing 44 D4/color
duplicates.  None collided with the 144 fixed-holdout pairs, the 4,308 ARC-2
training pairs, or the 180 same-concept pairs.  Six generated pairs (five
unique canonical hashes) reproduced only prior 12-budget versions of the same
mixed concept, leaving 101 canonical candidates incremental to all earlier
references.  The packaged corpus is
`/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix20_all6_20260824/pairs.canonical_unique.jsonl`
(SHA-256 `673980f836d51b1ce18d6efa68c377235e99602f96c4ddf2565158e99da4a8eb`).
This is strong evidence for the user's larger-budget suggestion at the program
consensus stage: the extra budget raised retained raw yield from 77 pairs over
four cases to 90 on those same four cases, and the full six-case run produced
101 new canonical candidates.  It still does not establish downstream ARC
generalization without a task-disjoint training/evaluation experiment.

The canonical pairs were also materialized as a deterministic, directly
trainable Qwen/NVARC chat shard.  Each eligible pair is used once as the
assistant target with the next two same-program pairs as demonstrations.  Four
source programs had at least three canonical pairs, producing 105 chat records;
one degenerate source retained only one canonical pair and was excluded rather
than borrowing demonstrations across lineages.  The gzip is reproducible
(mtime zero), 11,366 bytes, SHA-256
`ac7ba9236c706480aa13939579fa765c35dae24ba1a1d22a2c27454d01fc6b7c`,
and is retained at
`/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix20_all6_20260824/qwen_nvarc_chat_demo2.jsonl.gz`.
With the unchanged Qwen3.5-4B tokenizer, records span 324--1,309 tokens
(median 600, mean 635.4, 95th percentile 1,035), so this particular seed shard
does not require the 6K/16K training ceilings used for the public augmentation
corpus.
This shard is ready for an SFT ablation, but remains too small and too closely
related internally to claim generalization.

A second training shard mirrors NVARC-style presentation augmentation without
changing program lineage: 24 deterministic variants per target (three passes
over all eight D4 views), with a seeded color permutation that preserves color
0 and is shared by both demonstrations and the target.  It contains 2,520 rows
(315 per geometric view), represents the same 105 underlying targets, and has
reproducible SHA-256
`4286e8314555c5c61d58006f0810230dd12c1425e287a35320d012f2e5610f5c`.
The 249,591-byte gzip is retained at
`/media/jcole75/8T/arc2026-datasets/sdg/qwen36_mix20_all6_20260824/qwen_nvarc_chat_demo2_aug24.jsonl.gz`.
This is useful as a matched augmentation arm, not 2,520 novel puzzles.
The shard and its checksum-matched NFS copy are the input to the passive GH1
Qwen3.5 continuation/evaluation queue described above.
Its structural diversity is also narrow: one 30-pair program always maps
variable-size inputs to 6x6 outputs; the other viable programs are fixed
9x9-to-9x9, 3x3-to-9x9, and 10x10-to-10x10 families.  The downstream arm is
therefore a transfer falsification test for four concepts, not a realistic
replacement for NVARC's 100K-program corpus.

The matched 20-output-program run was then repeated with Lightning as the
input/output-program teacher while retaining the same six Qwen-generated mixed
summaries.  All 6/6 concepts passed and retained 180 raw pairs.  Only 8/24
input-program attempts were valid, but 104/120 output programs ran and agreed
with their synthetic demonstrations.  Canonical packaging removed 96 internal
D4/color duplicates and retained 84 unique pairs.  None collided with the 144
fixed-holdout pairs.  Against ARC-2 training plus every earlier generated
family, 46 raw pairs collided only canonically (none exactly); these represented
10 unique canonical hashes, all already present in the Qwen mixed families.
The Lightning follow-up therefore adds 74 canonical candidates to the prior
corpus.

This is useful teacher-diversity evidence.  Qwen produced fewer accepted
concepts (5/6) but 101 incremental canonical candidates; Lightning accepted
all six yet produced 74 incremental candidates and much heavier within-task
canonical duplication.  The models are complementary, but acceptance count
alone would have overrated Lightning's dataset diversity.  Both runs still
share the same four upstream Qwen summaries and therefore do not represent
independent semantic concept discovery.

The 84 Lightning canonical pairs were materialized into 82 two-demonstration
chat targets; two one-pair lineages were excluded.  The deterministic 24-view
D4/color version contains 1,968 rows.  The retained files are
`/media/jcole75/8T/arc2026-datasets/sdg/nemotron35_from_qwen_mix20_all6_20260824/qwen_nvarc_chat_demo2.jsonl.gz`
(SHA-256 `da0b34918bab3337f20b88b742c4ccad8eb3780f8045ee6c486e857f3dccdd43`)
and `qwen_nvarc_chat_demo2_aug24.jsonl.gz` in the same directory (SHA-256
`836a6e2217f14d723102ad92df898aae04bd226afe564292321521d962c7fd19`).

Artifacts:

- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_summaries/nemotron35_00576224_summary.json`
- `/lambda/nfs/east-3/arc2026-drm/overnight_20260823/runs/sdg_summaries/qwen36_00576224_summary.json`
- `/media/jcole75/8T/arc2026-runs/sdg_summaries_first20_20260823` (40 retained JSON artifacts)
- `docs/experiments/sdg_arc2train_first20_summary_20260824.json` (aggregate)
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/qwen36_00576224_program_consensus_pilot_v2.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/nemotron35_00576224_program_consensus_pilot_v3.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/nemotron35_from_qwen_summary_00576224_program_consensus.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/qwen36_batch19_aggregate_20260824.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/nemotron35_from_qwen_summary_first20_aggregate_20260824.json`
- `docs/experiments/nemotron35_from_qwen_summary_first20_holdout30_collision_audit_20260824.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/qwen36_mix4_aggregate_20260824.json`
- `docs/experiments/qwen36_sdg_mix4_training_sameconcept_collision_audit_20260824.json`
- `docs/experiments/qwen36_sdg_mix4_package_manifest_20260824.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/qwen36_mix20_all6_aggregate_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_training_sameconcept_mix12_collision_audit_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_holdout30_collision_audit_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_package_manifest_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_qwen_chat_manifest_20260824.json`
- `docs/experiments/qwen36_sdg_mix20_all6_qwen_chat_aug24_manifest_20260824.json`
- `/media/jcole75/8T/arc2026-runs/sdg_programs_20260824/nemotron35_from_qwen_mix20_all6/nemotron35_from_qwen_mix20_all6_aggregate_20260824.json`
- `/media/jcole75/8T/arc2026-datasets/sdg/nemotron35_from_qwen_mix20_all6_20260824/pairs.canonical_unique.jsonl`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_package_manifest_20260824.json`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_holdout30_collision_audit_20260824.json`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_training_prior_sdg_collision_audit_20260824.json`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_qwen_chat_manifest_20260824.json`
- `docs/experiments/nemotron35_from_qwen_mix20_all6_qwen_chat_aug24_manifest_20260824.json`
- The corpus length distribution (up to roughly 8K even in the smallest public
  configuration) confirms the user's concern that short-context CodeT5-style
  models are a poor match for the richer traces.

## Leaderboard/model-release chronology and hypothesis

Official Kaggle CSV snapshot downloaded at 2026-08-24 02:09 CDT:

| Team | Public score | Last submission (UTC) | Submissions | Members |
| --- | ---: | --- | ---: | --- |
| `nvbanana` | 72.08 | 2026-08-23 08:51 | 94 | `cpmpml`, `darraghdog` |
| `rabbithole` | 70.42 | 2026-08-23 02:22 | 66 | `cookizesong`, `xiezejian`, `yuhuake240506` |
| third place | 37.22 | 2026-08-21 21:10 | 144 | not used for attribution |

The pinned leaderboard CSV is retained under
`/media/jcole75/8T/arc2026-research/kaggle-leaderboard-20260824` with SHA-256
`00c4a90984913d272316615c1d9f79cbbc2a318e2fba293f610c32d2be95f4cf`.
It contains each team's current best row, not per-submission score history.
The 94 versus 66 submission counts show extensive iteration by both teams, but
do not reveal which individual submissions produced the score jumps or which
model artifacts they used.

A fresh official CSV at 05:27 CDT left both leading rows exactly unchanged:
`nvbanana` remained 72.08 / 94 submissions and `rabbithole` remained 70.42 /
66 submissions, with the same last-submission timestamps.  Third place made
one additional submission without changing its 37.22 best score.  The new CSV
is retained beside the first snapshot as
`arc-prize-2026-arc-agi-2-publicleaderboard-2026-08-24T10:27:28.csv`, SHA-256
`6dd956a1096e0de9309220fe9cb5b0c89834a49162dce3a474f2acab72b52662`.

Relevant dates:

- Nemotron 3 Nano 4B public release: 2026-03-16.  Its public card has no ARC
  post-training claim, but its size and context match the strongest private-
  derivative hypothesis.
- Qwen3.6 initial public release: 2026-04-15.
- NVIDIA SFT/RL ARC repositories appeared 2026-05-26; data/cards were publicly
  available in early June.
- Nemotron 3 Ultra, which lists the 192,016-example ARC-AGI Ultra corpus, was
  released 2026-06-04.  Its size excludes Kaggle four-L4 inference, but its
  data lineage was public before the July score.
- ARC Prize reported `nvbanana` at 67.5 on 2026-07-30.
- Nemotron 3.5 Lightning Hugging Face initial commit: 2026-08-04; announced
  model release: 2026-08-11.  Its card dates model work through May 2026, so an
  internal checkpoint could predate the public repository by months.
- JFPuget publicly said the team had passed 70% by 2026-08-20, after the
  Lightning release; this narrows the timing of at least one later gain but
  still does not identify what changed inside the submission.
- `nvbanana` reached 72.08 by the 2026-08-23 snapshot.

A public statement attributed to JFPuget says the approximately 70% system ran
without Internet access on only four L4 GPUs, with H100s improving speed rather
than being required for the score.  This is useful hardware-envelope evidence,
but it is a public repost of the team member's statement rather than a released
notebook, model manifest, or independently reproducible disclosure.  Four L4s
strongly favor an efficient trained solver, TTT, verifier, and ensemble pipeline
over an unconstrained giant-model explanation.  They do not exclude Lightning:
the NVFP4 30B/3B-active checkpoint is compact enough in weights to be technically
plausible across four L4s, especially with TensorRT-LLM, although our local probes
provide no positive evidence that this was the chosen model.

Deduction:

1. Public Lightning cannot explain the main rise to 67.5 because that score was
   reported before the model repository existed publicly.
2. NVIDIA team members could have had pre-release access, so chronology does
   not rule out an internal Lightning checkpoint.  It only makes public-release
   timing insufficient evidence.
3. The later 67.5-to-72.08 gain is temporally compatible with Lightning, but the
   local matched probes did not show a zero-shot/protocol advantage and timing
   alone cannot identify the model.
4. Lightning's own card confirms 192,016 synthetic ARC-AGI Ultra examples plus
   an undisclosed ARC-AGI gym environment.  That makes Lightning or a private
   derivative a serious component candidate, while simultaneously pointing to
   the private data/harness—not the base checkpoint alone—as the likely edge.
5. The early-June public SFT/RL data, NVARC's documented synthetic-data and TTT
   approach, private synthetic ARC-AGI-2 generation, candidate verification,
   and ensemble diversity are more plausible explanations of the July leap
   than a single newly released model.
6. `rabbithole` being close does not imply it recovered NVARC's exact base
   model.  Shared public data, similar transductive TTT, independent synthetic
   generators, tool-based search, and heterogeneous ensembles can converge to
   similar scores.
7. The four-L4 disclosure makes the hypothesis more specific: if a Nemotron
   checkpoint participates, it is likely one component inside a heavily
   optimized ARC-specialized pipeline rather than the complete explanation for
   the score.
8. Of the public NVIDIA architectures, Nano 4B best matches NVARC's documented
   4B ceiling; Lightning best matches the disclosed private ARC-data lineage.
   A Nano-size model trained from the Lightning/Ultra ARC pipeline is therefore
   a sharper candidate than either public checkpoint unchanged.

A public-artifact check found no current competition notebook or model from
either team that identifies their 2026 system.  CPMP's newest public ARC
notebook remains the November 2025 `arc2-trm-v31`, which adapts a TRM checkpoint
for 4,000 epochs over 128 augmentations on four GPUs.  Darragh's public Kaggle
history shows TensorRT-LLM and NeMo-Skills packaging work from July 2025, but
no public 2026 ARC checkpoint.  The three visible `rabbithole` member profiles
likewise expose no current ARC artifact: authenticated Kaggle API searches at
2026-08-24 03:00 CDT returned no ARC kernels, datasets, or models owned by
`cookizesong`, `xiezejian`, or `yuhuake240506`.  A negative public search does
not establish what private resources they use.  This footprint is compatible
with TRM/TTT plus efficient inference expertise for `nvbanana`, but it is not
evidence of the private submission's model.  A current Kaggle discussion that
suggests Nemotron SFT tools and a smaller trained model is explicitly community
speculation, not a team disclosure.

Pulled public notebook snapshot:
`/media/jcole75/8T/arc2026-research/kaggle-public/cpmpml-arc2-trm-v31`.

The most defensible current hypothesis is therefore: **the top systems are
pipelines, not identifiable single checkpoints**.  An NVIDIA-trained or
pre-release checkpoint may be one component of `nvbanana`, but the public
evidence and these experiments do not support claiming that Lightning alone is
the source of either top score.

## Public-source register

- NVIDIA model cards: [Lightning NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4),
  [Ultra BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16),
  [Ultra NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4),
  [Nano 4B FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8),
  [Nano 4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16),
  and the [Nemotron v3 collection](https://huggingface.co/collections/nvidia/nvidia-nemotron-v3).
- NVIDIA ARC corpora: [SFT](https://huggingface.co/datasets/nvidia/Nemotron-SFT-ARC-AGI-v1)
  and [RL/gym](https://huggingface.co/datasets/nvidia/Nemotron-RL-ARC-AGI-v1);
  the Hub-linked third-party SFT derivative is
  [Lumi-v2-llm-jp-4-8b](https://huggingface.co/SousiOmine/Lumi-v2-llm-jp-4-8b).
- Qwen model sources: [Qwen3.8 project repository](https://github.com/QwenLM/Qwen3.8),
  [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), and
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).
- Competition evidence: [official Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard),
  [ARC Prize 2026 competition page](https://arcprize.org/competitions/2026/arc-agi-2),
  and [ARC Prize 2025 results](https://arcprize.org/competitions/2025).
- NVARC implementation: [public repository](https://github.com/1ytic/NVARC)
  plus the pinned local 2025 paper at `tmp/pdfs/nvarc_2025.pdf`.
- The four-L4 and passed-70% statement is available only through a public social
  mirror in this audit; it is treated as a team-attributed statement, not a
  released implementation manifest.

## Validation and next decision gates

Post-05:30 CDT state:

- GH1 had completed both synthetic-data ablations and their evaluations.  At
  05:25, a new tmux session restarted the original W2048 full-mask run from
  the retained step-1,700,000 checkpoint; at 05:30 it was at step 1,700,446,
  using 67,104 MiB and 100% GPU.  It was left intact.
- GH2 remained with its pre-existing owner.  Its g3 W2048 evaluation had
  completed at 4.1667/30 official exact score; the queued g1 LongT5 arm was at
  9/30 cohorts and cohort 9 step 600/800.  The two Qwen continuation/evaluation
  watchers remained passive behind the whole owner session.
- The local workstation had rebooted abruptly at 05:14:54 after the earlier
  Xid 79.  No local GPU work was restarted; at 05:29 `nvidia-smi` could not
  communicate with the driver.

Validation after all experiment/report updates:

- 50 focused tests passed in 6.33 seconds;
- Ruff passed on the new overnight utilities and their focused tests;
- Python compilation, shell syntax checks, JSON parsing, and
  `git diff --check` passed.

The focused Ruff result is not a claim that the entire pre-existing dirty
worktree is lint-clean; a broader scan still reports unrelated/import-order
debt in existing Qwen/CodeT5 files, which was not rewritten as part of this
campaign.

Promotion gates for follow-up work:

1. Require at least one exact query on the fixed prefix before expanding an
   expensive protocol to all 15 tasks.
2. Treat dense/shape gains as diagnostic only; do not promote them as solves.
3. For SFT, use a GH200 or sequence packing/offload before attempting the full
   60K-row corpus; the 3090 8K arm is not memory-safe as written.
4. Compare Lightning and Qwen under matched prompt, sampling, token, tool, and
   candidate-validation budgets.
5. For synthetic ARC-AGI-2 generation, retain generator lineage, canonical task
   hashes, and strict holdout blacklist checks before training.
