# Public15 returned-task diagnosis

Inspected live checkpoint48 ctx256 records on 2026-09-22 around 00:20 UTC.
First five returned tasks: 247ef758, 3dc255db, 4a21e3da, 53fb4810,
581f7754. All retained the starter solver and failed training verification
with NotImplementedError. Initial solver stages stopped at the configured
six unchanged-source steps, not a wall-clock timeout. Nonthinking rescue
then exited normally without an artifact (four generic refusal endings;
53fb4810 ended after 40 output tokens). These are artifact-delivery failures,
not five measured wrong generalized algorithms. Dashboard now distinguishes
NO SOLVER, TRAINING FAIL, and HARNESS ERROR.

The 256k server log inspection found no recurring prior HTTP400 context error.
Original request76 raw capture confirms a complete HTTP200 SSE response with
40 completion tokens and finish_reason=stop; proxy did not truncate it.

Label-safe diagnostic replay, same captured request76 history and seed:
- Base, nonthinking, nonstreaming, max2048: write tool call,1775 tokens;
  extracted solver content compiles as Python.
- Checkpoint48, same: write tool call,1487 tokens; content compiles.
- Base and checkpoint48 thinking max2048: both use the budget on reasoning;
  neither produces code before length termination. Not a fair full solve eval.
- Checkpoint48 streaming max2048:1059 completion tokens.
- Checkpoint48 streaming max32000:1790 completion tokens.
Both streaming replays proceed to code/tool generation rather than the original
40-token stop. This does not identify streaming or output limit as causal.
Seed alone does not establish bitwise reproducibility under different batches.
No diagnostic generated program has been credited as a verified solve.

Remote evidence: runs/rlvr_rescue_diagnostic_20260921 under the GH200 NFS runs
directory; original source capture in checkpoint48 ctx256 /checkpoint_48/capture.

Next bounded treatment: retain the current completed-attempt evidence, then
test a continuation when rescue exits without changing the stub. Include the
training-only failure and require an actual file edit; compare artifact yield
and training verification, not just natural-language willingness. Do not modify
ongoing arm policy mid-run or use public test labels as feedback. The six-step
guard and compaction handoff remain additional mechanisms to investigate.

## Authorized restart without unchanged-solver cutoff

User approved removing the six-step interruption. Restarted a fresh queue `arc-rlvr-public15-untimed-nostep-ctx256-20260921`, with run suffix `public15_untimed_nostep_ctx256_20260921`. All five launchers explicitly use `--max-unmodified-solver-steps 0`; inspected call site maps zero to None (disabled). Task and run deadlines remain disabled. Server/client/output limits remain 262144/65536/32768, concurrency 15. Order: checkpoint 48, base, 12, 19, 34. Earlier ctx256 artifacts preserved; queue stopped. Repeated-observation guard and per-tool execution safeguards remain unchanged. Dashboard collector and hourly monitor now target the new queue. Bash syntax checked for all launchers.

Startup correction: another task acquired the shared GPU lock: PID 1744206, run_gh200_dots3_note_iq2xs_opencode_smoke_20260921.sh, compiling llama.cpp. Preserved that workload; successor queue now waits on the shared lock before launching checkpoint48. It is queued, not yet generating.
