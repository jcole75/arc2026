# Short teacher to 27B control: final result

The control returned all 15 public-evaluation tasks and 23 query records with
**3/15 official-equivalent top-1 and top-2 (20%)**. Independent workstation
scoring of the exact submission reproduced the observer result. Completion
took **52.77 minutes including the teacher**, or **3.41 score points/hour**:
39.91 minutes for coder startup and execution, plus 12.86 teacher minutes.
The adjacent JSON contains task-level results and input artifact hashes.

This is better than the matched 9B coder's 2/15 in 58.50 minutes, but it misses
the joint score/runtime goal. The panel is the same repeatedly exposed random15,
not the independent confirmation panel. No leaderboard score is claimed.

Process completion does not mean every reasoning attempt finished: the final
raw-event audit found eleven unchanged solver stubs ending at exactly 32,000
output tokens with `reason=length`. Those are response-budget delivery failures.
Four programs passed training; three earned official query credit. The final task also spent ten minutes in its own CPU search before returning
to inference. The frozen run was allowed to finish without intervention.

The next comparison began at 2026-09-10 01:56:05 UTC. It adds the existing
single terminal-artifact recovery continuation, preserving the original native
session and all earlier accounting. Panel, teacher notes, model, seed, serving
settings, c15, and the 3,600-second startup-inclusive coder budget are unchanged.
No per-task timeout or step ceiling is added. The separate network-checker fix
and paused tool-first policy are excluded. There was a 171.59-second gap after
the control terminal marker for final preparation, validation, and dispatch.

The recovery feature's three focused tests passed against the actual frozen
bundle, and the remote controller validation passed before launch. Real
continuation behavior and any score gain remain unproven until observed.

The final raw-event audit covers 92 completed steps, 6,873,432 input tokens and
634,323 output tokens. With the teacher, the recorded pipeline total is
8,090,475 tokens. Input counts include repeated contexts and do not represent
uncached computation; requests without a completed step event are excluded.
