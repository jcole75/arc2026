# Qwen3.8 nonthinking-compaction random15 tail audit

As of **2026-09-08T22:41:26.765735Z**, this is a read-only metadata audit of the active text arm of
opencode_rlm_nonthinking_summary_random15_20260908. It did not read query
answers, hidden labels, or host scores, and did not change the run.

## What is still running

The remote collector has 14 rows for 10 unique tasks (last records.json
mtime **2026-09-08T21:40:47.650628Z**). Five task IDs remain absent from that
file but have live scratch/session state:

| Task | Metadata classification | Evidence |
|---|---|---|
| 6e4f6532 | recent model activity | assistant build turn through 22:34:21Z; 15 compaction messages, 14 completed |
| 2d0172a1 | recent model activity | assistant build turn through 22:33:16Z; 16 compactions completed |
| 4c7dc4dd | recent model activity | assistant build turn through 22:34:27Z; 16 compaction messages, 15 completed |
| 7b3084d4 | waiting/indeterminate | last assistant build turn 22:29:53Z; no terminal marker |
| faa9f03d | waiting/indeterminate | last assistant build turn 22:31:20Z; no terminal marker |

The generator PID 115263 was still alive at 22:36:11Z, with 12 bwrap/OpenCode
processes observed. The five scratch snapshots all had a 212-byte seeded
solver.py and no solver_done.json; that is only a point-in-time observation.
A quiet task cannot be called a repeated-analysis failure from this evidence
alone.

## Native REPL, compaction, and cost shape

Across the five tails, the persisted training journals contain **40 REPL cells**
and **478 native tool parts**. There were **70 compaction-agent messages** in
SQLite; **69** had a completed stop record at the metadata sample. Two
journals contain one error-marked cell each, but the error text was not read.
No exact duplicate cell-body hashes occurred within any one task. This supports
substantial exploration/compaction but does not prove semantic progress.

SQLite message accounting across these five tasks:

- root/build: **9,053,600** tokens (7,068,804 input and 1,984,796 output);
- compaction: **2,485,538** tokens (2,356,955 input and 128,583 output);
- combined input share: **81.7%**; compaction alone: **21.5%** of message-accounted tokens.

The summed compaction message duration is **1,770.011 seconds**. It is nested and
concurrent accounting, so it is not wall time and must not be subtracted from
task elapsed time.

The token fractions above are SQLite message-token accounting. The message rows exposed `input`, `output`, `total`, and `reasoning`, but no cache-read field; therefore any provider cache-read tokens are outside this fraction. These numbers are not provider-billed tokens or wall cost.

The frozen command preserves context-size=65536, solver output-limit=32768,
and concurrency 15. Native requests observed in the matched route reserve
max_tokens=32000; the persisted REPL cells use output_limit=24000. The
bundle's sole treatment is qwen27_nonthinking_matched, which sets
enable_thinking=false for native compaction requests while preserving root
solver settings.

A request-level scan of the run's HTTP capture metadata found 92 explicit
enable_thinking=false requests (89 complete, 3 incomplete/error) and 571
default/unknown requests (564 complete, 7 errors), plus 4 parse-error/incomplete
capture directories. Explicit false requests had no reasoning characters or
input tool calls, with p50/p90 summed-request durations 23.37/35.43 seconds.
These are transport-shape measurements across the run, not a task-level quality
or wall-time comparison. The continuation phrase seen in 553 request bodies is
only a prompt-overhead marker.

## Recommended next factor

After the local native-REPL delivery diagnostic passes, run one paired,
pre-registered public comparison changing only the opt-in native REPL tool
versus the existing bash-mediated REPL. Hold the model, panel, seed,
concurrency, context/output budgets, native 32000 reservation, prompt, stop
rules, server profile, capture protocol, and qwen27_nonthinking_matched
compaction policy fixed. Measure source publication timing/hashes, training
terminal status, REPL/tool/compaction counts, task wall time, first durable
candidate time, and capture completeness. Do not combine it with helper-token,
prompt, state-ledger, or output/context changes; keep public scoring host-only.

## Provenance and limitations

- plan: eval_out/opencode_rlm_nonthinking_summary_random15_20260908/bundle_text_arm/PLAN.json, SHA256 0df1bd36f51e8c312a06896603411d5a4fee09cccfa2d0b43dcb18de101472bf;
- command: eval_out/opencode_rlm_nonthinking_summary_random15_20260908/bundle_text_arm/COMMANDS.json, SHA256 be47ed459036e4178f4f84fcbf8c55527b7c4b8d8d8057f560f94ad032c486f4;
- run records: /media/jcole75/8T/arc2026-runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/records.json;
- remote scratch/SQLite: /lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/scratch;
- remote HTTP metadata: /lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_nonthinking_summary_random15_20260908/text/http_capture.

The records file is stale relative to live scratch state, HTTP requests are not
joined to task IDs in this report, and SQLite counters are nested/concurrent.
No inference-quality conclusion is made from these cost or activity measures.
