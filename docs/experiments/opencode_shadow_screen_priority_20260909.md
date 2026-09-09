# Screening moved to the next GPU boundary

The two-seed development15 screening pass now waits for the active native
control, instead of waiting behind the continuation, early-hypothesis, and
teacher/coder experiments. The active reference retains its frozen settings.
The forecasts remain shadow measurements: they do not choose tasks, select
answers, or stop solver work.

The transition archive is
`/media/jcole75/8T/arc2026-runs/opencode_shadow_priority_transition_20260909`.
It retains the old shadow plan, dispatch/admission records, the new plan,
and exact controller-retirement evidence. The old waiting native-treatment
controller, PID 687870, was retired before inference. Its solver plan, source,
inputs, manifest, run ID, capture registration, and downstream dependencies
are unchanged.

The shadow plan now has SHA-256
`5a505a7c2341c821e0ad501a470f78ec8b8a68d9724637f50a1fea45ee9e3c50`.
Only its predecessor path and summary path changed. The old transient systemd
unit disappeared when stopped; it was recreated with the same queue command.
The readmitted shadow queue is PID 1777500. It still requires the control's
real successful completion and an empty GPU before starting its owned server.

The native-treatment relaunch gate is deployed as PID 1783688 and verified
waiting for screening. Local tests and remote source/ownership checks passed.
It requires the
shadow's real `TERMINAL`, successful `RESULT.json`, and `COMPLETED`, then
dispatch the unchanged frozen treatment. The treatment independently checks
its original control predecessor and empty GPU. No fake completion markers
are used. The fresh-original gate may dispatch its controller after screening,
but its frozen single-call predecessor still prevents early GPU admission.

New inference order: active native control → two shadow screens → native
treatment → early-hypothesis treatment → single-call teacher/coders → fresh
original → the two development solver measurements. Screening startup and
requests are reported separately; they are not silently charged to the
native-treatment experiment clock. Any later routing comparison must charge
screening to its shared runtime allowance.

The host forecast evaluator now reports full-denominator complete, abstain,
and missing counts, plus paired seed agreement with task as the independence
unit. Two seeds over 15 tasks do not create 30 independent tasks. Predicted
seconds remain conditional on success and are not yet a validated scheduling
cost. There are no screening accuracy or speed results at this boundary.
