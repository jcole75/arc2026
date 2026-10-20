# Shared Flash-Next pruning record — updated 20 October 2026

Author: GPT-6 (Codex). All numbers below are existing measurements except the
CPU-only identity/overlap audit explicitly labeled here.

**20 October update:** the consolidation includes Son's
[new vLLM fast-load stack](../../flashnext_vllm/README.md). Its
`keep384_jack.json` contains exactly the same target expert IDs as Jack's original
ARC2 prune25 in all 48 layers; the audit now enforces this equivalence. It served
a first completion in 191.9 seconds on Kaggle L4x4. That is a startup result,
not the sustained deep-context throughput/quality comparison still needed below.
The loader's parameter-hash equality is against the same materialized INT4
checkpoint; it does not establish that the added INT4 quantization preserves ARC2
accuracy relative to the earlier NVFP4 stack. See the
[measurement](../experiments/flash_next_kaggle_fast_load_20261020.md).

## What is established

Jack's ARC2 prune25 is the starting point for a Flash-Next replacement experiment.
On the same 172 public-eval outputs truncated at 64k, it solved 64 versus the
27B's 53. That implies a rough throughput break-even of `53 / 64 = 0.828` times
the 27B's throughput, assuming the measured token-efficiency advantage transfers.
It is a planning estimate, not a replacement qualification.

The best recorded prune25 L4 results in Jack's handoff remain below that target:
about 163 generated tok/s with six resident streams without MTP, or 152 with
three resident streams and MTP-3. These are different configurations/windows;
compare like-for-like depth and whole-run accounting before claiming a gain.
The handoff reports deeper pruning increasing residency but hurting ARC2 quality:
dev40 prune25 22/40, prune37.5 19/40, prune50 12/40. These are not three-seed
verdicts or SGLang quality qualifications.

Sources: [Flash-Next handoff](../HANDOFF_FLASHNEXT_20261019.md),
[C24](../experiments/task_c24_20261016.md),
[C27](../experiments/task_c27_20261017.md). The later handoff includes runtime
measurements that the older C27 preparation report did not yet have.

## The two approaches now available together

| Work | Calibration and ranking | What it adds |
|---|---|---|
| Jack C23b | 60 ARC2 **training** tasks, 48 for ranking / 12 held out; 408k routed prefill/decode tokens at a 24k cap; top-10 routing mass, count, ID | ARC2-specific masks, capture/replay and physical SGLang pruning |
| Son recovered 384 / 336g | Exact kept rows recovered from deployed ARC3 checkpoints; original selection traffic is not established by these artifacts | Reproducible lists, explicit draft lists, nonuniform allocation at mean 336 |
| Our full-model analysis | 7.07M prefill tokens of ARC3 training-game transcripts, held-out games excluded; frequency-weighted expert-output contribution; protected experts | Output-norm saliency, protection heuristics, full-model and domain comparison tools |

Our old analysis first replayed the original router on a pruned model's hidden
states. The later `*_full` lists use the full 512-expert model and supersede that
approximation. Keep the earlier artifacts as history. Their numbers measure ARC3
routing, not ARC2 accuracy; prefill calibration also does not cover long decode.

Jack's router masking on GH200 changes choices without freeing weights. His L4
loader removes experts physically and slices router rows. MTP needs separate
handling: C27 uses target layer 47's keep-list for the draft, while Son's recovered
files carry an independent `mtp` list. The ARC3 contribution lists cover only the
48 target layers, with no measured draft policy.

## Identity and compatibility

[The registry](../../configs/flashnext/team_pruning_registry.json) pins 12 mask artifacts
by SHA256 and records domain, status and draft policy. Run:

```bash
python3 scripts/audit_team_pruning.py
python3 scripts/audit_team_pruning.py --json
```

The CPU audit verifies all digests and expert IDs, then compares original-numbered
kept sets. Jack's ARC2 prune25 and Son's 384 share **332.5 of 384 experts per
layer on average** (318–352). Each has about 51.5 selections per layer absent
from the other. Jack's prune25 and our ARC3 contribution-ranked 384 share 330.3.
These overlaps show that the selections differ; they do not identify the better
ARC2 model.

Son's 336g retains 233–423 experts per layer, mean 336. Our allocation variant
retains 229–406, also mean 336. C23's current loader accepts **uniform** counts
divisible by EP4. Those nonuniform masks cannot be converted into a runnable
C23 mask by renaming keys or padding IDs. Uniform keep-list masks still need an
explicit source-pinned conversion and an MTP decision before deployment.

The newer vLLM pruner has `--allow-uneven` and a per-layer plugin, so nonuniform
support is no longer entirely absent. Its plugin still requires each layer's
count to divide by the EP size. Son's recovered 336g violates that constraint in
43 of 48 target layers at EP4. Do not round counts or add experts silently;
choose and qualify an explicit compatible recipe and draft policy.

Our ARC3 analysis found Son's 336g already near its routing-objective optimum:
2.14% mean contribution lost versus 1.84% for the allocation variant. That small
proxy gap does not establish a quality gain. More relevant to ARC2, dense varied
digit rows put 28.8% of routing on Son's removed experts, versus 2.6% for the ARC3
game control. Measure ARC2's actual prompt and generated-grid representation.

Sources: [recovered-mask analysis](../../research/bubba/docs/2026-10-01-son-336g-mask-scored.md),
[full-model method](../../research/bubba/docs/2026-09-28-arc-expert-usage.md),
[domain probes](../../research/bubba/docs/2026-09-29-what-the-idle-experts-do.md).

## Next shared experiments

1. Expose and test a 64k generation cap in the Flash-Next submission builder.
   Upstream commit `d5896ef4` has already fixed its memory fraction to 0.90;
   that completed work is retained. This consolidation adds no solver-recipe change.
2. Compare prune25 at 64k with MTP-0 and MTP-3, admission-aware residency and the
   same-cap 27B baseline. Measure sustained generated tok/s after the pool fills,
   retractions/preemptions, useful output coverage, cold start and total wall time.
3. Reuse our contribution/protection methods on Jack's ARC2 training capture,
   adding longer decode traffic representative of the proposed cap. Compare
   routing-mass and contribution rankings at the same uniform 384 count first.
4. Test candidate quality on independent task IDs with matching prompts, budgets
   and seeds, including marginal solves beside NVARC. Only then consider deeper
   or nonuniform pruning and the loader changes it requires.

Top-k reduction changes active compute rather than resident weights. Jack's work
found quality loss and limited throughput payoff in the tested regime. Our older
review proposed corrected normalization as a distinct method; that proposal has
no shared ARC2 result here. Expert merging and naive top-k reduction are not the
first experiments in the unified queue.
