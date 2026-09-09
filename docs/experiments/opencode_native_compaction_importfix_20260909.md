# Native compaction bundle import repair

The original September9 control failed all15 task workers before model
solving: its newer evaluator imported RLM_STATE_PROMPT unconditionally from
an older frozen support module that did not export that optional constant.
The outer generation wrapper exited0 despite the worker failures. Its empty
submission is an infrastructure failure, not evidence of model accuracy.

Root stopped the successor treatment before task generation and paused the
three downstream controllers to prevent the same error cascading. Original
bundles, source logs and records remain intact. The repaired pair uses new
run IDs ending `_importfix1`; the only evaluator change moves the optional
constant import into the `rlm_state_ledger` branch. Both arms keep that feature
disabled and retain the same prompts, seed, task panel, concurrency and model
limits. Their support module is unchanged.

An isolated dynamic import check reproduces the failure with the old bundle
and passes both repaired bundles. The independent compatibility audit also
passes actual model-free scratch setup, fallback CLI parsing and all31
manifest entries. The corrected local evaluator contains the same repair.

The new control and treatment were dispatched at10:53:25 UTC with controller
PIDs687867 and687870. The control server was directly verified starting;
treatment waits for control. New host capture watchers and scoring observers
are registered for these run IDs, and the dashboard API reports the corrected
control running and treatment queued with matching dispatch receipts.
The integrated import, observer, scorer and dashboard tests passed131 cases.
This is repaired admission evidence; model-backed generation still needs
verification after startup.

The exact hash, launch and verification receipts are under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_random15_20260909_importfix1_prepared/`.
The initial preparation receipt predates the minimal source repair; use
`IMPORT_FIX_RECEIPT.json` and `ROOT_DISPATCH_VERIFICATION.json` for final
bundle hashes and actual dispatch. The downstream queue replacement is
recorded separately after its own validation and launch.

## Model-backed admission follow-up

After startup, the remote pilot admitted15 tasks at concurrency15. The model
server returned successful HTTP200 completion responses and the pilot no
longer reported the missing import. The first host capture scanned15 tasks
with zero infrastructure failures. This establishes model-backed admission;
no completed-task accuracy claim follows from it.

## Downstream queue restored

Both early-hypothesis arms were cloned with the same minimal import repair
and queued behind native treatment. The single-call successor was rebuilt
from its authoritative metadata_v2 bundle after the first prepared clone
failed the public-evaluation provenance gate; that draft controller was
retired before inference. The accepted single-call run ends `_importfix2`
and passes the strict public binding check for15 tasks/23 queries. All five
replacement controller handles were verified live, with the control active
and successors waiting. Exact IDs, PIDs and plan hashes are recorded in
`RESTORED_QUEUE_RECEIPT.json`. Superseded queued controllers and observers
were stopped; original experiment artifacts remain preserved.
