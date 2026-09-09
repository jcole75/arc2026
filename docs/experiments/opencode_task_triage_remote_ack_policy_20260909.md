# Triage capture remote ACK policy (2026-09-09)

The outcome-ledger producer now has an optional `--capture-ack-directory`
mode for registered early-submission captures. This mode is separate from the
existing bounded-offset `--capture-clock-receipt` mode and requires both the
bound `--registered-capture` execution and an explicit `--capture-ack-host`.

Each JSON file in the ACK directory must be a receipt produced by
`scripts/acknowledge_arc_early_snapshot_remote_clock.py`. The producer checks
the receipt self-hash, label-free flags, explicit SSH host, remote upper-bound
timestamp, and every snapshot artifact hash/path against the already loaded
capture execution. A receipt for an unbound snapshot, a different execution,
or a different host is rejected. The producer only reads the directory; it
does not create, replace, or acknowledge files.

An ACK proves that the complete snapshot existed no later than its returned
remote timestamp. It does not provide an exact publication time or prove that
an unacknowledged snapshot was unavailable before the budget horizon. For each
task, ACKs with `remote_ack_unix <= admitted_unix + solver_budget_seconds` are
eligible. Among eligible ACKs, the producer selects the latest original
capture publication (`submission_durable_unix`), never the latest ACK time and
never the host score curve. It reports that candidate as
`ack_banked_fractional_top2_credit`; the ordinary
`fractional_top2_credit` remains `null`, with the task classified as unknown or
censored when later or missing ACKs could change the final answer. This
ACK-banked credit is not a mathematical lower bound on the original
latest-publication-by-horizon score: an unacknowledged later snapshot could
have been available before the horizon and replaced the selected candidate.

The output also declares `ack_banking_policy`, whose
`ack_banking_policy_top2_score` is a separate full-denominator policy score.
It credits only `ack_banked_fractional_top2_credit` and assigns unbanked
records zero; it does not estimate or lower-bound the original
latest-publication-by-budget score. The original score remains unknown or
censored. This is an explicitly conservative banking policy. It must not be
mixed with a bounded remote-minus-host offset receipt, and its records should
not be fed to an evaluator as ordinary observed-by-budget labels without a
separate predeclared protocol that understands the distinction.

Example shape:

```text
python3 scripts/produce_opencode_task_triage_outcome_ledger_20260909.py \
  --run-root RUN_ROOT \
  --registered-capture CAPTURE_EXECUTION \
  --capture-ack-directory ACK_DIRECTORY \
  --capture-ack-host ubuntu@192.222.56.189 \
  --panel-manifest PANEL_MANIFEST \
  --solutions HOST_SOLUTIONS \
  --output HOST_OUTCOME_LEDGER.json
```

The ordinary registered-capture path remains available with
`--capture-clock-receipt`; the two timing modes are mutually exclusive.
