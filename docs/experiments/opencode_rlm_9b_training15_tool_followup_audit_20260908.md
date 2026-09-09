# 9B RLM tool and context follow-up audit

This addendum audits the retained native tool metadata for `332efdb3` and
`4258a5f9`. It does not load query solutions, query labels, or host scores. The
pilot archive was live and had `5`
records when read; the selected-record digest is
`40eb260e55d7b385c3653027c50de7f5b4a2aed084984b4e68763e9aca95d42c`.

## Failed glob

The first call in `4258a5f9` was a native `glob` request with exactly the pattern
`*.py` and no path argument. OpenCode recorded `status=error` and an empty output.
The reduced local trace omits the native error field, but the authoritative remote
event log records the exact error: `ripgrep execution failed`. A read-only probe of
the same L4 image found no `rg` executable in `PATH`, `/usr`, or `/opt` at the
checked depth. The native glob backend therefore lacked its ripgrep dependency in
this deployment image or its sandbox-visible environment. This is a runtime-image
issue, not evidence that `*.py` was malformed. The sanitized receipt is
[`opencode_rlm_9b_glob_error_receipt_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_9b_glob_error_receipt_20260908.json).

The same configuration successfully performed a workspace listing and native
reads in both selected records. This was not a literal-tool replay: both records
have one segment and `literal_tool_replays=0`.

## Inspection behavior and prompt access

The first trajectory lists the workspace, reads `solver.py`, `arc_data.json`, and
`tests.py`, runs a training check, and edits the solver. The second adds the failed
glob, then lists and reads the same workspace files, performs a verbose training
diagnostic, runs a failing check, repairs the solver, reruns the check successfully,
and writes the final source. This is a model recovery sequence around a real
training failure, not a harness-generated replay loop. The extra inspection is a
reasonable efficiency target, but its duration is not isolated by the receipt.

The prompt does expose a useful interface: a persistent training-only REPL with a
`train` list of dictionaries, `llm_query(question, context)`, two helper calls,
8192 generated-token allowance, 90-second call limit, and no query-input access.
The implementation journals both helper start and finish records, usage,
completion state, errors, elapsed time, and a config-derived seed rule
([`arc_rlm_support.py`](/home/jcole75/arc2026/scripts/arc_rlm_support.py:55)). Its
recorded `arc_training_repl.py` and `arc_rlm_support.py` hashes match the current
source, so this instrumentation description is tied to the deployed pilot files.
The event record itself does not store the seed, and `LocalModelRelay` can replace
the request seed from `ARC_OPENCODE_SAMPLING_SEED`; no actual helper seed was
transmitted in these selected records because both used zero helper calls. The
retained tool arguments contain no literal `arc_training_repl.py` or `llm_query`
invocation, no REPL journal/helper stage is represented in the selected records,
and both report zero helper calls. The interface was present but unused in the
recorded trajectories.

## Recommended single-factor experiment

A parent audit reports that 9 of 10 recent GH helper attempts timed out before
content. That must be treated as a delivery-canary problem, not as evidence about
helper reasoning quality. First run a two-task canary that captures request seed,
content presence, terminal marker, finish reason, usage, and elapsed time. Only if
that canary succeeds should the matched control/treatment run on the same 15-task
training panel:

- Control: the current optional-helper prompt and configuration.
- Treatment: add one prompt instruction requiring one compact REPL summary cell and
  exactly one `llm_query` call before writing `solver.py`.

The future workspace now retains native `state.error` only when non-null, with
regression coverage for an error-status tool with empty output; the active frozen
bundle was not resynced or changed. The deployment image still needs ripgrep or a
working native-glob fallback before any active run uses glob.

Then keep model, seed, concurrency, context/output limits, sandbox, stopping rules,
and panel fixed. Record helper start/finish/completeness, actual transmitted seed,
usage, elapsed time, tool calls/errors, time to the first training-verified
artifact, and total startup-inclusive task time. This directly tests the
unmeasured RLM claim.
