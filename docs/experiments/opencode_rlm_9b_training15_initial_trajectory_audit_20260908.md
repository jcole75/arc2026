# Initial 9B RLM trajectory audit (two records)

This is a bounded, label-safe audit of the two pilot records named in the handoff:
`332efdb3` and `4258a5f9`. It reads structural trace metadata only. It does not
load query solutions, query labels, host scores, or generated grid contents.

The live archive was observed with three records when read. The audit deliberately
freezes only the two named IDs. The observed archive SHA256 is
`0b8782afcbc6c9691e20ad1ca92715dffa4408017ab7271179ab8f7f05d20793` and the selected-records digest is
`40eb260e55d7b385c3653027c50de7f5b4a2aed084984b4e68763e9aca95d42c`. The machine-readable companion
contains the full scalar audit receipt.

## What the traces show

Both records are real single-stage code trajectories. Each wrote a solver,
executed training-only validation, captured two source snapshots and two training
snapshots, and committed a candidate. Both stopped after an artifact was observed
by the validated watcher. Neither ran runtime recovery or the no-write rescue.

| task | solver seconds | events | completed model steps | tool calls | tool errors | provider input / output / total tokens | final / reasoning-capture chars | stop |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `332efdb3` | 183.59 | 16 | 4 | 6 | 0 | 39143 / 1849 / 40992 | 449 / 2739 | validated_watch |
| `4258a5f9` | 275.65 | 24 | 7 | 10 | 1 | 78568 / 2946 / 81514 | 250 / 2267 | validated_watch |

The selected records total **459.24 solver seconds**, 11 completed model steps,
117,711 provider input tokens, 4,795 provider output tokens, and 122,506 reported
total tokens. These token sums cover completed steps only. The top-level record
`usage` objects are empty; reasoning capture has no token count, and both captures
allow a partial last turn. The provider reports zero separately counted reasoning
tokens, but that does not establish that the model performed no reasoning because
reasoning tokens were explicitly not separately reported.

The first trace has six successful tools: two `bash`, three `read`, and one
`edit`. The second has ten calls: one failed `glob`, five `bash`, three `read`,
and one `write` after the failed lookup. No `task` or `subagent` name appears in
the retained tool traces; the event-log contents were not read. The configured
pilot concurrency is 15, but these two records alone do not establish how many
native model requests were admitted at once.

## RLM-specific conclusion

The RLM bridge is enabled, with depth one and two permitted helper calls, but both
records report `helper_calls=0` and `helper_usage_incomplete=0`. No helper seed,
helper model variant, helper output limit, or helper duration is recorded in these
records. The 9B result from these two trajectories is therefore evidence about the
direct code-only path with the RLM bridge present, not evidence that recursive
helper calls helped or hurt.

The failed `glob` in `4258a5f9` was later traced to the remote image lacking the
ripgrep dependency used by the native glob backend, so it is runtime overhead rather
than model waste. The extra reads and shell calls before the final write remain an
efficiency hypothesis, but the trace metadata alone cannot isolate their duration. The `332efdb3` trace also has
multiple inspection calls before its edit, which should be treated as an
optimization hypothesis rather than a diagnosed fault.

For a real RLM comparison, the next matched run should persist one row per helper
request and response: parent call ID, seed, model/effort variant, output limit,
elapsed time, completion state, and whether the response was empty or truncated.
That measurement can be added without exposing query labels or scores to the
solver.

## Provenance and limits

- Model metadata: `qwen35-9b-l4-tp2-context65536`, configured concurrency
  `15`, context `65536`,
  output limit `32768`, Landlock sandbox.
- Both stages report `validated_watch`, artifact observed, no timeout, and no
  step-cap stop; return code `-15` is the watcher termination signal in these
  records.
- Reasoning capture source is `opencode_sqlite_with_wal`, status `recovered`, with
  `partial_last_turn_possible=true` for both records.
- This report is an interim training-panel trajectory audit. It contains no
  accuracy claim and must not be used as public-evaluation evidence.
