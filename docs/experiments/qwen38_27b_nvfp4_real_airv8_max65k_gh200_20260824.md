# Qwen3.8-27B NVFP4 real AIRV8 at 65k output on GH200 (2026-08-24)

## Conclusion

The larger-budget real AIRV8 run scored **4/5 top-1 and 4/5 top-2 exact** on
the fixed ARC-1.5 tasks. It recovered tasks 11 and 24 beyond the 24,576-token
AIRV8 arm while retaining tasks 20 and 34. Task 21 remained unsolved.

The winning inference configuration is:

- official Qwen thinking sampler: temperature 1.0, top-p 0.95, top-k 20,
  min-p 0.0, presence penalty 0.0, repetition penalty 1.0, seed 0;
- 65,536 maximum output tokens per model turn;
- the model's full 262,144-token context;
- eight independent dihedral AIRV views, eight concurrent sequences, 52 GiB
  fixed KV allocation, MTP-2, and up to 12 stateful Python tool rounds.

The full model context is part of the setting. A 65,536-token allowance with
only 131,072 context eventually fails once a retained tool conversation exceeds
65,536 prompt tokens. At 262,144 context the final 40 saved view rollouts had
no retained HTTP, context, memory, or transport error.

## True AIRV semantics

This run performed five tasks x eight independent transformed model solves =
40 rollouts. Each rollout transformed all training inputs, training outputs,
and the test input; used a separate model conversation and persistent Python
session; inverse-transformed any candidate into canonical coordinates; and
then participated in canonical majority voting.

The eight views were identity, `rot90`, `rot180`, `rot270`, `hmirror`,
`vmirror`, `dmirror`, and `cmirror`.

## Results

| Task | AIRV result | Exact views | Valid candidates | Unique candidates | Winning votes | Completion tokens | Summed view time |
|---|---:|---:|---:|---:|---:|---:|---:|
| task 11 | **hit** | 5/8 | 8 | 4 | 5 | 427,104 | 4,960.4 s |
| task 20 | **hit** | 8/8 | 8 | 1 | 8 | 311,928 | 4,065.3 s |
| task 21 | miss | 0/8 | 1 | 1 | 1 wrong | 797,991 | 11,018.7 s |
| task 24 | **hit** | 8/8 | 8 | 1 | 8 | 306,743 | 4,051.0 s |
| task 34 | **hit** | 8/8 | 8 | 1 | 8 | 260,249 | 3,059.4 s |
| **Total** | **4/5** | **29/40** | **33** |  |  | **2,104,015** | **27,154.8 s** |

Task 11 demonstrates real voting rather than pass@8 alone: five views voted
for the exact grid and the three remaining views produced three distinct wrong
grids. Tasks 20, 24, and 34 achieved perfect 8/8 cross-view agreement. Task 21
consumed the largest budget but produced only one valid candidate, which was
wrong.

The authoritative result contains 13,184,993 prompt tokens, 2,104,015
completion tokens, and 15,289,008 total tokens. Retained summed view time was
7:32:34.8. Accounted active evaluator wall time was **4,805.85 seconds
(1:20:05.85)**, including a 3,880-second offset for the interrupted first
checkpoint segment. Aggregate retained completion throughput was 437.8
tokens/s, and summed-view/wall compression was 5.65x.

Peak observed HBM was 88,493 MiB. The idle 262k server used 77,203 MiB. Its
52 GiB KV pool exposed 1,492,433 tokens, or 5.69x concurrency at the absolute
262,144-token ceiling. In practice eight requests ran concurrently with no
vLLM waiting or scheduler preemption because their live histories remained
well below the worst-case ceiling.

## Controlled comparison with 24k AIRV8

| Real AIRV8 arm | Exact tasks | Exact views | Wall time | Retained completion tokens | Peak HBM |
|---|---:|---:|---:|---:|---:|
| 24,576 output, 131,072 context | 2/5 | 5/40 | 1,368.13 s | 1,035,216 | 88,493 MiB |
| **65,536 output, 262,144 context** | **4/5** | **29/40** | **4,805.85 s** | **2,104,015** | **88,493 MiB** |

The larger arm used 2.03x the retained completion tokens and 3.51x the active
wall time, but gained two tasks and 24 exact transformed views. The score gain
came from task 11 moving from 0/8 to 5/8 and task 24 from 0/8 to 8/8. Task 20
improved from 1/8 to 8/8; task 34 improved from 4/8 to 8/8. Task 21 remained
0/8 despite much deeper tool use.

This makes the 65k/262k arm the best tested NVFP4 real-AIRV setting on these
five tasks. The 24k setting is faster but prematurely truncates many reasoning
trajectories before their first tool call.

## Checkpoint repair and accounting caveat

The clean 262k campaign was checkpoint-resumed after one task-21 view grew so
long that reserving a fresh 65,536-token response exceeded even the full model
context. The evaluator was repaired to halve only that turn's allowance on a
context-limit rejection and to automatically rerun context-failed checkpoint
entries. Seventeen focused tests pass, including the fallback payload and all
eight geometric round trips.

The failed checkpoint entry was excluded and rerun successfully as a clean
miss. The final artifact has exactly 40 retained views and no backend error.
Several other in-flight views were interrupted and later rerun; their discarded
work is not included in the JSON usage totals. Logged last-seen counters establish
at least 477,846 additional discarded completion tokens, so actual server work
was at least 2,581,861 completion tokens. The 4,805.85-second active wall figure
does include both evaluator segments but excludes the short code-repair pause.

## Artifacts

Local root:

`/media/jcole75/8T/arc2026-models/qwen38/eval/qwen38_nvfp4_compare_20260824/real_airv8_max65k`

Authoritative result:

`nvfp4_ctx262k_max65k_sampling_seed0_real_airv8_fixed5.json`

The protocol-invalid 131k-context pilot is retained under `aborted_ctx131k/`.
Server and GPU telemetry are in `remote_logs/`.
