# Short teacher → 9B: final result

The 15-task public-evaluation pilot completed naturally with **2/15 official-equivalent
top-1 and top-2 (13.3%)**, in **58.50 minutes including the teacher**, or
**2.05 score points/hour**. This misses the joint score/runtime target. Park
further broad 9B experiments and evaluate the same notes with the queued 27B
control before spending more on this branch.

The coder used 45.64 startup-inclusive minutes; the complete reused teacher
cost was 12.86 minutes. All 15 tasks and 23 query rows returned, with one task's
two rows rejected by the protocol checker. Those rows remain zero in the full
denominator. The controller and child receipts confirm natural completion and
exit zero; no task or run timeout stopped this pilot.

Unique raw `step_finish` events account for 102,570,557 coder tokens: 101,385,902
input tokens and 1,184,655 output tokens over 1,611 steps. Adding the teacher's
582,720 tokens gives **103,153,277 recorded pipeline tokens**. Input totals
count repeated contexts; the API reported no separate cache-token counts even
though server telemetry showed prefix-cache reuse. These are request token
counts, not a measure of uncached computation. Requests lacking a completed
step event are not included. Raw traces include the protocol-rejected task,
whose usage is absent from its final reduced record.

Six tasks encountered seven context-overflow events; the client continued
afterward. One task emitted malformed tool markup without executing a tool.
Four programs passed training, but only two solved their query outputs.
Another task was rejected by a confirmed protocol-checker false positive
involving a Python `nc` variable. A quote-aware checker fix passed local tests;
the task still failed all three training pairs, so this does not add a solve.
The canonical submission and score have not been rewritten.

The panel has six previously disclosed exposure IDs and is not untouched
confirmation. The teacher supplied one natural final and 14 explicitly
unfinished analyses. This result establishes neither general 9B capability
nor a competition score.

The adjacent JSON records exact clocks, per-task scores, raw-event usage,
errors, and content hashes. Generation and selection had no query labels;
final grids were compared against solutions only on the workstation.

At 01:13:19 UTC, the existing remote queue launched the 27B control, roughly
7.5 seconds after the 9B terminal marker. Its inference was verified at c15;
the tool-first treatment was subsequently paused before inference after the
control exposed response-limit delivery failures. Terminal artifact recovery is
being prepared as the next treatment. The 27B coder comparisons have
a frozen 3,600-second startup-inclusive global budget, no per-task timeouts,
and the same separately charged teacher cost.
