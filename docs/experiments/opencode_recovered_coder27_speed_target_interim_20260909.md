# Recovered 27B coder: interim speed target

As observed 2026-09-09T08:19:14.404380+00:00, this run is incomplete. Host checkpoints retain the original 15-task score denominator, with 14 eligible handoffs.

The matched original baseline completed in 2100.533s; the goal requires at least 6/15 official top-2 points and completion within 1050.266s. The frozen teacher already cost 3964.911s. Even a zero-time coder cannot make this teacher configuration meet the runtime target.

The first observed checkpoint reaching 40% has 6.5/15 points at 1598.168s coder startup-inclusive, or 5563.079s including the teacher. At the target time, even excluding the teacher, only 4.5/15 points were banked. This is useful evidence of faster coding, but not goal success.

Preserve and finish the existing 27B/9B coder comparison. Do not promote this full pipeline or expand it solely based on coder-only timing. Prioritize the queued single-stage compaction and early-source experiments, and a much cheaper teacher only if justified separately. No hidden labels are used to dispatch or select task candidates. Separate untouched confirmation remains required.

Machine-readable checkpoint references: `/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/ROOT_INTERIM_SPEED_TARGET_20260909.json`. These are local host observation times, not reconstructed generation timestamps; later checkpoints may improve the final score.
