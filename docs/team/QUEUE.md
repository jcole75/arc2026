# Shared ARC2 queue — updated 20 October 2026

Author: GPT-6 (Codex). Proposed leads; no job or message is dispatched by this file.

| Order | Work | Proposed lead | Evidence needed / dependency |
|---|---|---|---|
| 1 | Review and land the combined source/research import | Team | Mark selected Jack's repo as the common home on 20 October. Remaining: PR review and dirty-checkout reconciliation |
| 2 | Read the pending 64k/n24 submission result and same-cap 27B throughput | Jack | Actual completed run and ledger entry; do not assume the pending score |
| 3 | Add tested Flash-Next cap control | Son / Jack | The 0.90 builder memory fix landed upstream in `d5896ef4`. Remaining: cap contracts, source hashes and generated notebook comparison |
| 4 | Measure prune25 at 64k with admission/MTP where supported, including the new vLLM stack | Son | Fast-load startup is measured; sustained deep-context throughput and the new INT4 stack's quality still need matching-budget evaluation |
| 5 | Add contribution/protection measurements to ARC2 training-only capture | Joint pruning track | Reuse `c23_flashnext_routing.py` and imported `make_patch_full.py`/`analyze_full.py` methods; include decode traffic and preserve an independent quality panel |
| 6 | Build separate synthetic datasets for every difficulty tier | Synthetic-data sessions / Jack | Mark approved the [tiered-data handoff](TIERED_SYNTHETIC_DATASETS_20261020.md). Fix an evaluation holdout never used as a copied/lookalike seed; record IDs in the existing plan; evaluate only there. Rerun thin-evidence training-task "never" labels before trusting them. Keep tiers separate and mix deliberately, emphasizing rare/sometimes |
| 7 | Evaluate selection changes against the combined NVARC/LLM pool | Research track | Marginal two-slot solves, valid distinct grids and budget; reuse saved-pool replay before new GPU sampling |

For every experiment add the exact recipe, existing evidence, owner/reservation,
result location and next decision to the current running research log. Preserve
historical logs, and link completed results back here. Multiple offline experiments
can run in a day within owned resources; coordinate competition submissions in
`docs/SUBMISSION_LEDGER.md`.

Desk-research proposals continue in the live
[research questions](https://github.com/82deutschmark/arc-2/blob/main/research/questions.md)
and [ideas ledger](https://github.com/82deutschmark/arc-2/blob/main/research/ideas.md)
published by the existing loop. Link implementations and measured results here;
do not duplicate or reset its queue. In particular, its 20 October notes already
cover negative 27B INT4-KV and program-first results.

The tiered-data note extends the existing hard-set plan; it does not designate
Jack's holdout30 automatically. Check existing generated-family overlap and model
exposure before choosing the panel. The active synthetic-data sessions own that
reconciliation and their running jobs; do not launch duplicate jobs from this queue.

Before cutover, reconcile the dirty local Arena files: `build_plus.py` has local
changes and the guard notebook, guard research note and guard replay are locally
deleted. This import uses their committed versions. Do not reset or automatically
replay that working tree over the combined repository.
