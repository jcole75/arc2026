# Training-ranked partial candidate salvage pilot

The seed20260910 first-candidate/thinking-repair solver is unchanged. A separate bubblewrap worker consumes immutable program snapshots, checks visible training pairs, and applies candidates to prompt-only query inputs. It has no solution access and sends no model feedback. It consumes CPU time concurrently with the model; verification, shutdown, and startup all count against the same 990-second solver cutoff and 1049.046848-second acceptance budget.

Strict main predictions remain separate. The auxiliary selector ranks only training fit, keeps distinct predictions, and preserves entire candidate provenance. At cutoff, the owner stops its consumer group and selects the latest immutable prediction checkpoint whose completion marker modification time and receipt durability time both precede STARTED+990. It never republishes late worker outputs into the measured answer. A completed strict answer stays first, its distinct second answer is preserved, and a missing or duplicate second slot may use a training-ranked side candidate. Strict availability comes from submission_candidate_available metadata, not the grid values; [[0]] is a legitimate prediction and empty slots are []. Query solutions are used only by the local host scorer after predictions are frozen.

The root audit corrected three issues before dispatch: post-cutoff republishing, missing natural-completion finalization, and treating [[0]] as a sentinel. The synthetic cutoff test rejects a late checkpoint and preserves a strict [[0]] while filling the second slot with the earlier distinct candidate. Actual remote input/parser/worker propagation and bubblewrap configuration were validated before launch.

Run: opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910

PLAN SHA: e205dd19cec4474ddfbacdfbac9b391948f87f0e8f64e5586c2ba2dbf4b8a1a1

Manifest SHA: a68bd9290ee4c26cb48be9b964153ffbbdfa5ebcfa2d67b04c7601ce7df624ff

Dispatched06:42:49UTC after the predecessor completed06:35:11UTC. The 458.64-second idle handoff was caused by this launch correction and is retained in ROOT_PREFLIGHT.json; it is not part of the per-run startup clock. A paired preload repeat is queued for automatic handoff to avoid repeating that idle gap.
