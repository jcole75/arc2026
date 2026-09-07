# DRM-only best-guess Kaggle candidate

User authorized notebook preparation and push, not competition submission.
Pushed private kernel `jcole75/drm-g3-1750-pool0-airv128-audited`, version 1.
Pullback verified NvidiaL4 / nvidiaL4, offline and private.

Settings: W1280 step1600000; groups3; trainbatch12; 3500 task epochs with
1750 optimizer-update cap per cohort; pool0 with online D4/color/translation;
Adam-Atan2 and EMA0.999; train/eval seeds20260817; AIRV128, evalbatch32.
This follows the selected local g3 recipe plus the frozen AIRV128 result
(6.0/30 versus5.5/30 at AIRV8), not a demonstrated global optimum. The original
5.69 recipe also reproduced6.0/30 locally, so pool583 is not an established
cause of the hidden score gap. See the later user-reported outcome below.

The separate private dataset `jcole75/arc2026-drm-audited-code-20260905`
contains only the64 hash-verified runtime files exercised by the successful
four-L4 integration test, not the dirty working tree. Dataset status ready.
Notebook checks runtime and checkpoint hashes before hidden execution.

Public mode writes structural smoke evidence and empty submission placeholders;
it starts no solver, installs no dependencies and loads no model. Hidden mode
clears inherited DRM overrides and executes the full branch. Deadline is12h
with600s buffer. Coverage audit records incomplete execution without discarding
completed predictions or raising merely because coverage is partial.

Thirteen relevant local tests pass. Saved-version runtime verification is
separate from any future hidden competition score. Public execution was still
running at the first post-push check; subsequently COMPLETE. Downloaded
visible_smoke.json confirms VISIBLE_FAST_COMPLETE and solver_started=false;
submission.json was downloaded successfully. No competition submission performed.

## Later user-reported competition outcome — 2026-09-05

The user reports the latest submission scored **4.44** and completed in
approximately **4 hours 40 minutes**. This is provisionally associated with
the candidate above; the exact competition receipt/version has not yet been
independently matched. The earlier statement about no submission describes
the agent's push-time actions, not this later user-reported result.

If this is the candidate above, it is 1.25 leaderboard points below 5.69 and
9.17 below 13.61. Removing pool583 and increasing AIRV to128 did not recover
the score in this combined configuration; this is not an isolated pool ablation.
The elapsed time alone establishes neither complete coverage nor a crash.
The notebook preserves partial results and returns successfully even when its
coverage audit is incomplete. The four-L4 local integration pass therefore
does not establish full coverage of this hidden rerun. Visible structural-smoke
outputs are not hidden-run telemetry. Cause remains unresolved.
