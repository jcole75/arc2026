# ARC-2 confirmation-panel readiness

**Audit date:** 2026-09-09  
**Scope:** metadata and provenance only; no query answer grids, query labels, or
model predictions were read, and no GPU or remote process was changed.

## Finding

The existing `confirmation15` is a plausible panel for a fresh, stateless
replication, but the current artifacts do not prove that it was held out from
all prompt, policy, checkpoint, or routing decisions. It was selected with a
frozen random seed before the full-120 result was available, without a
score/answer filter, and with zero overlap with the known training/collection
exposure set. However, all 15 IDs have prior evaluation evidence, and the later
user-stopped full-120 RLM run contacted all 15: fourteen have complete archived
entries and the fifteenth has a retained partial trajectory.

Model contact is not the same as tuning or weight training. The full-120
receipts say that no distillation dataset was built and no training was
started, and the current Qwen bundle has no adapter/checkpoint argument. A
fresh stateless run can therefore still be informative. The retained teacher
trajectories and unknown model pretraining lineage mean that the panel should
not be called model-unseen.

The unresolved question is narrower and more useful: were any per-task
outcomes, scores, or trajectories from these 15 IDs used to choose the current
candidate's prompt, policy, checkpoint, or routing rule? The existing
provenance artifacts do not provide a complete use log for the entire research
program. Until that question is answered, the strongest defensible label is
**prior-evaluated, training/collection-disjoint, pre-registered replication;
tuning separation unknown**.

## Evidence reviewed

| Artifact | Evidence relevant to readiness |
| --- | --- |
| `eval_out/opencode_rlm_confirmation_eval15_20260908/PANEL_MANIFEST.json` (SHA-256 `078410a2131ea72af093bd1ec0ab8fc2cad99d49885ef7159d80f461b6e3e98c`) | 15 IDs, 35 eligible candidates, seed `20260908`, frozen at `2026-09-08T02:48:43Z`; no score/answer filter; zero known training/collection overlap; `historical_untouched=false`; no query labels or outputs in the manifest. |
| `docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json` (SHA-256 `f507c7a29d920e89f3d6c16ac81752f4785839cf02d0ea5be76646fa6b7870d1`) | Confirms the panel was disjoint from the scanned training/collection exposure union, but has direct prior generated and scored coverage for all 15 IDs. It records that full-120 *results* were not used for selection; that is selection independence, not later model-exposure independence. |
| Full-120 `distillation_archive/RETENTION_POLICY.json` (SHA-256 `43dd626b75a762acd29afab02d903140d180dfaf00b4b393010cb2dcbe13fd65`) | The user-stopped run archived all 120 task IDs and explicitly places all 15 confirmation IDs in the reserved confirmation set and in future-training exclusions. Its stated purpose is preserving raw teacher trajectories before any future training dataset is built. |
| Full-120 `distillation_archive/RUN_INDEX.json` (SHA-256 `53c94678a428c9a32d9d466ac7d0d9ca27d679e13b7fd71ea5919b8c64e017d7`) | Contains 117 completed task entries. Fourteen of the 15 confirmation IDs are present with complete markers; `8b7bacbf` is the one absent completed entry. |
| `docs/experiments/opencode_rlm_active_tail_20260908.md` | The three tasks omitted from the 117-entry index were retained as active partial trajectories: `8b7bacbf`, `b6f77b65`, and `b9e38dc0`. Thus the missing confirmation entry was contacted by the model even though it did not become a completed result. |
| `docs/experiments/opencode_shared_backfill_20260908.md` | Records the user stop at 117/120 and 55.5/120 banked top-2 points; this is a partial reference, not natural completion. |
| `eval_out/opencode_rlm_matched_public_pairs_20260908/confirmation15/DEFERRED.json` (SHA-256 `4604a562af3ee2e5c3aadd0608d1acb05bd7044550e3c9b8fd1544c7039d8daf`) | The planned confirmation run was deferred before start: no STARTED marker, no GPU work, and no new confirmation inference. This preserves the panel's prior exposure status; it does not create a clean panel. |
| `eval_out/opencode_rlm_matched_public_pairs_20260908/confirmation15/PLAN.json` | States that the default text RLM candidate was fixed before this comparison and that no selection used this comparison or confirmation labels. This is useful prospective protocol evidence, but it does not audit every earlier experiment or prove that no confirmation traces were read elsewhere. |
| `docs/experiments/opencode_task_triage_protocol_20260909.md` and `docs/experiments/opencode_l4_matched_promotion_protocol_20260908.md` | State that the triage gate and promotion protocol do not use confirmation outcomes for fitting or selection. These are scoped protocol assertions; they are not a complete retrospective audit of all historical public-evaluation decisions. |

The set calculation is metadata-only:

```text
full-120 retention IDs = 120
full-120 completed RUN_INDEX IDs = 117
missing completed IDs = 8b7bacbf, b6f77b65, b9e38dc0
confirmation IDs in completed RUN_INDEX = 14/15
confirmation IDs with completed-or-partial full-120 contact = 15/15
```

The full-120 status/retention receipts also record
`query_labels_or_solutions_copied=false`, `training_started=false`, and
`training_dataset_built=false`. Those facts limit claims about label leakage
and weight updates. They do not answer whether an analyst later inspected a
task's prior score or trace when making a research decision.

## Correct classification

There are three distinct claims:

* **Model-unseen:** false. All 15 IDs have prior evaluation evidence, and all
  15 were contacted by the full-120 run when partial trajectories are included.
* **Disjoint from known training/collection data:** supported by the current
  task-ID audit, with the usual limitation that served-model pretraining is
  unknown.
* **Held out from tuning of the current candidate:** unresolved. The panel was
  selected without its scores and before full-120 results, and scoped protocol
  records say confirmation labels were not used. No artifact reviewed here
  proves that all earlier per-task scores/traces were excluded from every
  prompt, policy, checkpoint, or routing decision.

The user stop at 117/120 changes the number of completed full-120 results, not
the interpretation of the 14 complete plus one partial task contacts. It also
does not by itself imply a weight update or distillation event.

## Minimum honest confirmation definition

For the current goal, freeze the candidate policy now and run the existing
`confirmation15` statelessly with no answer feedback, adaptation, distillation,
routing, or post-hoc policy change. Preserve the exact candidate source,
prompt/policy hashes, model/checkpoint identity, panel manifest, runtime plan,
and host-only scoring receipt. Before calling the result an independent
confirmation, perform a narrow use audit over the decision artifacts: show
that these task IDs' per-task outcomes, scores, and traces were not used to
choose the candidate or its operational limits. If that audit cannot be
completed, report the result as a prior-evaluated replication with unknown
tuning separation.

Excluding every task ever contacted by a model is a stronger **model-unseen**
criterion, not a prerequisite for a fresh stateless confirmation. Under that
criterion, the current 120-task public set has no remaining 15-task panel,
because the full-120 run contacted all 120 (117 complete and three partial).
Meeting that stronger criterion requires a genuinely new task source or an
external holdout frozen before any model-facing request.

The competition's hidden scoring channel is separate from this local
public-task provenance question. A Kaggle submission can be evaluated by its
hidden score without calling it a clean local confirmation panel; its notebook,
model lineage, and any public-task exposure should still be documented.
