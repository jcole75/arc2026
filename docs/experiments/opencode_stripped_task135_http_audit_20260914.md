# Stripped-prompt task `135a2760`: root and helper HTTP audit

This is one **failed, censored task** in the exposed ARC-AGI-2 public30
development panel. It is not a score improvement or a claim about the whole
prompt arm. The reproducible [coverage receipt](opencode_stripped_task135_http_20260914.json)
maps archived requests by the root event session ID, the first task-tool result,
and exact equality between each root task-tool prompt and its helper's first
forwarded user message. The receipt hashes every mapped request and retained
response; no query output label was read for solver feedback.

## Coverage and outcome

The sealed stripped-prompt archive has 10 root requests and **23 helper
requests** for this task: seven in the first explore helper and 16 in a second
general helper. The copied root event files show only the first `task` call;
the second appears in root HTTP response sequence 473 after the event log's
unclosed tail. Its 1,534-character prompt is byte-for-byte the first user
message of helper sequence 481. Thus the event-only count of one `task` call
understates this task's actual two launches. The two saved partial response
prefixes are root sequence 219 and second-helper sequence 1583; their missing
tails remain audit gaps. This maps 33 of the archive's 1,612 request directories,
and is not complete run-wide HTTP coverage.

The first forwarded root request (sequence 11) uses model `qwen38-nvfp4`,
`max_tokens=32000`, an 824-character system message (SHA-256
`dc395afa801265588da2e2ccd0145240f287abb736d48a1350f755021a94896a`),
and a 3,651-character task message (SHA-256
`c3bfa5a1a82ac775f5a7a3e18f0f4c0116f9f522200ac38edb6790ca6b16216f`).
The task message explicitly forbids copying or executing visible test inputs;
the system says to write `solver.py` and verify on the training pairs. The
later compaction request (sequence 178) carried 76,539 characters of user
context, including the long earlier reasoning. These are actual forwarded
payloads, not a configured-prompt inference.

Three response streams ended with `finish_reason=length` and no tool call or
solver write in those responses:

| Sequence | Role | HTTP duration | Generated reasoning characters |
| --- | --- | ---: | ---: |
| 47 | root | 599.55 s | 67,125 |
| 801 | second helper | 744.51 s | 71,723 |
| 1212 | second helper | 762.64 s | 72,654 |

Those three streams total **2,106.70 seconds**, about 65.4% of the 3,219.82
seconds summed across this task's 33 captured HTTP requests. The requests span
3,245.55 seconds from the first root start to the last partial helper start;
these are task-specific elapsed/HTTP figures, **not** additive c16 run wall time
or independently metered GPU cost. The host-score row marks `135a2760`
unreturned (one query, zero credited outputs), and the archived final
`solver.py` remains the 212-byte `NotImplementedError` stub. The missing final
helper tail does not establish what it would have done after cutoff.

## What the content shows

I read root sequence 47's entire 67,125-character reasoning stream in nine
sequential chunks. It inferred a plausible periodic-pattern-repair family
from the two training pairs, then repeatedly hand-counted and reinterpreted
the 29×29 visible test grid because it understood the prompt as barring that
grid from code/REPL inspection. It considered period fitting and overfitting
issues but never made an executable candidate in that request. Sequence 178
then compacted the reasoning into an explicit next step to write a rough
solver; the next root requests instead rechecked files, used a wrong
`/home/user/arc/tests.py` path, found `/workspace`, and re-read the same
training files. Root sequence 224 delegated a read-only training-grid report.

The first helper did compute training-room structures; its completed report
could have been useful. But it was requested after the root had already read
and reasoned over those same training grids. The second helper was asked to
list and print essentially the entire workspace and produce another detailed
training report, explicitly **"do not write any files"**. Its sequence 766
compaction summary still describes a read-only report; sequence 1186 later
argues that the autonomous artifact contract overrides that instruction and
plans a solver. Yet sequences 801 and 1212 each spend over twelve minutes in
length-limited reasoning, and the final solver remains a stub. I subsequently
read the second helper's **entire** 71,723-character sequence 801 and
72,654-character sequence 1212 reasoning bodies in sequential chunks of at
most 16,000 characters. Both have zero streamed tool calls and end at
`finish_reason=length`. Sequence 801 derives a plausible roomwise periodic
repair solver from the training pairs and writes a substantial `solver.py`
sketch **inside reasoning text**, but never invokes `write` or `bash`. Sequence
1212 opens by saying it will now write the solver, then discovers errors in
its period-selection heuristic, repeatedly rechecks the same candidate
periods, and also ends mid-analysis without a tool call. A 512-character
nonoverlapping block check found 16 of 141 sequence-1212 blocks repeated
earlier in that same response; this is a rough exact-overlap indicator, not a
semantic repetition rate. The helper's unresolved self-critique may be useful
reasoning, but no candidate reached the training verifier. All helper tool
results, the other forwarded conversations, and the two partial tails still
require sequential review. No complete semantic audit of all 33 forwarded
conversations is claimed by this report.

This failure has at least three separable mechanisms: long pre-write reasoning
over the visible query grid; compaction/resume that loses momentum and repeats
environment discovery; and delegation of read-only work when the scored task
needs an executable artifact. The complete second-helper reasoning adds a
fourth mechanism: a coherent code sketch remains in hidden reasoning, while
the model spends two full-length responses on an untested heuristic. A
candidate fix is a repeated no-action recovery that asks the model to save
its current fallible program and get training feedback, while preserving the
option for useful late repair after a first long reasoning response. A
separate single-factor `task`-tool visibility ablation would test whether
delegation is net helpful under the same c15 panel, model, seed/order, and
charged hour. Do not infer benefit from this one failed task: the first helper
found real structure, other tasks may benefit, and a changed trajectory may
trade away correct outputs. The falsifier is prospective top-2 output/time,
candidate delivery, and false-lost-helper analysis against a matched control.
