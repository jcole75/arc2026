# NVARC 4B proposal adapter: throughput screening

The first runtime gate passed: the trained proposal adapter loaded in the
released Uno engine and reproduced both short AR grid outputs exactly. This
admits a larger synthetic throughput test; it does not establish ARC accuracy
or competition runtime savings.

The prepared fixture is
`/media/jcole75/8T/arc2026-runs/nvarc_uno_grid_benchmark_20260909_prepared`.
It freezes 15 synthetic 8x8 copy problems (seed 20260909), with two demonstrations
per prompt, 383 prompt tokens and 71 expected grid-output tokens. Its prompt
SHA256 is `2d3dad8c09988f08836103f8f8db795b8205ec2d1cc734c834401d2070baa66f`.
No public-evaluation answer is used in these prompts or targets.

Compare true AR and adapter-enabled Uno at concurrency 1 and 15, using the
same base checkpoint, prompts, greedy decoding, 256-token completion limit,
1024-token model context and local RTX 3090. AR uses block size 1; Uno uses 4.
Each case runs in a separate child process under the shared local GPU lease.
Retain raw outputs, termination reasons, exact agreement, grid-copy correctness,
generation throughput, model load and whole-process timing, acceptance per
sequence forward, memory and failures. The fixed AR-before-Uno order permits
cache/order effects; startup comparisons must disclose them.

Reject a quality-preserving speedup claim if outputs differ, requests fail or
hit the output cap. Even a completely passing synthetic run only justifies
testing representative ARC grid generation. The 16-step adapter was trained on
short cropped windows, so acceptance on longer prompts is unknown.

Before a competition recommendation, test the actual NVARC inference workload,
including test-time-adapted weights, augmentation and selection. A draft adapter
trained against the unadapted checkpoint may have different acceptance after
test-time training. Compare official top-2 and completed query coverage at a
fixed whole-pipeline budget, including training and rescoring. An isolated decode
speedup cannot be substituted for the goal's matched completion-time gate.

The earlier three-task NVARC timing profile decoded only 3/5 queries and was not
a complete quality baseline. Its measured decode share can motivate this test,
but cannot establish final score or whole-pipeline speedup.

## Dispatch

Root launched `arc-nvarc-uno-grid-benchmark-20260909.service`, invocation
`c3bac4801d764afb99fa69d6bd9e988a`, after real-input preflight and four focused
tests passed. The parent PID was 1265532; the first AR child was 1265660.
The launcher is a frozen copy under
`/media/jcole75/8T/arc2026-runs/nvarc_uno_grid_benchmark_20260909_launcher`;
`ROOT_LAUNCH_RECEIPT.json` records exact source hashes and argv. Outputs go to
the separate `nvarc_uno_grid_benchmark_20260909` run directory. The benchmark
prefill budget is 8192 tokens, enough for all 15 prompts at concurrency 15;
the per-request context limit remains 1024. `STATUS.json` now records all four
cells complete with return code 0; this proves completion of the synthetic
benchmark, not a competition speedup.

## First completed pair: concurrency 1

Both AR and Uno returned all 15 expected grids exactly, with scheduler-confirmed
EOS termination and no output cap. Each returned 1,065 grid tokens (1,080 raw
tokens including EOS). AR generation took 101.7218 seconds at 10.4697 tokens/s;
Uno took 28.7297 seconds at 37.0697 tokens/s, a measured 3.5407 ratio in this
single ordered pair. AR used 1,065 sequence forwards; Uno used 674, with 54
lookaheads and 1.5801 accepted grid tokens per sequence forward.

The first pair is a synthetic measurement, not a demonstrated competition
speedup. Its result-file child-process wall ratio is 3.5013 and its generation
ratio is 3.5407, while the Uno accepted-token ratio is 1.5801. AR model
construction took 467.9507 seconds and Uno 45.8943 seconds. The parent status
clock reports startup-inclusive walls of 660.2483 seconds for AR and 196.8763
seconds for Uno. These cold-load and fixed-order measurements are affected by
external-disk/cache state and are not model-only speed evidence.

## Completed concurrency-15 pair and final matrix

The c15 cells also completed all 15 prompts. Both decoders returned the exact
synthetic copy for 15/15 prompts, terminated with EOS, hit no completion cap,
and reported no failures. Each prompt returned 71 expected grid tokens (72 raw
tokens including EOS), so the four-cell denominator is 15 prompts per cell,
not a partial or filtered subset.

| pair | AR child wall (s) | Uno child wall (s) | AR generation (s) | Uno generation (s) | child-wall ratio | AR/Uno forwards | Uno accepted tokens/forward |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1 | 647.6952 | 184.9875 | 101.7218 | 28.7297 | 3.5013 | 1,065 / 674 | 1.5801 |
| c15 | 323.7735 | 263.7020 | 20.8247 | 18.5814 | 1.2278 | 1,065 / 658 | 1.6185 |

At c15 the generation-time ratio is only 1.1207, while the child-process wall
ratio is 1.2278. Parent startup-inclusive clocks are 336.6125 seconds for AR
and 276.8832 seconds for Uno. Uno used 73 lookaheads at c15 (54 at c1), with
1,065 accepted output tokens in either case. The decoder telemetry is aggregate
only: `decode_timing.enabled=false` and `forward_records` is empty in every
cell, so these files cannot attribute the wall difference to a particular
GPU-forward or kernel path.

The matrix is complete and internally consistent for this fixture, but it is
not order-balanced: AR always ran before Uno at c1 and c15, and each cell
loaded a fresh engine while sharing filesystem/cache state. AR and Uno also
have different active weights (base checkpoint versus base plus the proposal
adapter), so cold model-load times are not a matched decoder-only cost. The
adapter was trained for 16 steps on short cropped windows; no test-time
adaptation, augmentation, selection, or full ARC pipeline was exercised.

The correct conclusion is limited to exact synthetic-copy preservation and a
measured c15 throughput difference under this ordered local run. It does not
support an ARC-quality claim, a whole-pipeline completion-time claim, or a
general Uno speedup claim. The next useful confirmation is an order-balanced,
repeated run followed by the real NVARC workload with test-time-adapted
weights and host-side quality/coverage accounting.

## Final receipts and checksums

The immutable run scope is `COMPARISON.json` with
`quality_claim=none` and `scope=Synthetic grid-copy throughput only; no ARC
score`. The status receipt binds all four cases to the same prompt manifest
and plan. Key hashes are:

| artifact | SHA-256 |
|---|---|
| `PLAN.json` | `005698527c8c3ab579fca81002b37b83d24b5fbf6af67febaab72dfcc15d82c4` |
| `PROMPTS.json` | `b0dd816d5cf25193c74431409096413d0642ad16bf9bdc7eb01668133630475f` |
| `STATUS.json` | `33dee9c4d2ebff0e4d3a5d4f8f80e516ecf4f4b3905770f6ef06667fc367427b` |
| `COMPARISON.json` | `e0d3a94cf3a706aeeb33663694dc68ef314999903b79fa505afba2e0cd580129` |
| `ar_c1/result.json` | `9ac498c744d8682df86e1e387472c5a0a0cb53918b917bbc791f3b375c26e625` |
| `uno_c1/result.json` | `8b744cecd3cef90ddfd41393c798d394c8e4bdc26a1a3a499fc371e1f6184f6e` |
| `ar_c15/result.json` | `7a1135d7cb56b5dd5eb912f4a7ffeb26363b99552c721fc04168b7e547b86cfa` |
| `uno_c15/result.json` | `1e74b9c88d9c396238906649c8edff3e9b84b1bc127f9bb21631c2e7ca94cfb5` |

The source receipt binds commit `b1cb7af9eda01342cc4e861ec2b135acf810c6d7`.
The base checkpoint files and adapter files retain the hashes recorded in the
plan; the adapter model hash is
`944a209d607cf673876b31af92f76a67027c32f5fee93a7f458ae54e4b44380a`.

## Decision after the first matrix

Advance only to an order-balanced warm timing repeat, not a competition
recommendation. The c15 generation ratio is 1.1207. Even if that ratio transferred
to a pipeline spending 67% of its time decoding, Amdahl accounting would predict
only about 1.078x total throughput (roughly 7% less time), not half the completion
time. The 67% share came from an incomplete three-task profile and this is an
illustrative calculation, not an observed pipeline result.

A separate opportunity is replacing the existing HF decoding loop with a
resident batched engine; that needs its own matched teacher and full-pipeline
control. Do not attribute that backend improvement to the proposal adapter.
The TTT teacher must affect all prefill/verification rows, with the proposal
adapter affecting draft noise rows only; see
`nvarc_uno_ttt_integration_audit_20260909.md`.

## Warm timing repeat dispatched

Root launched `arc-nvarc-uno-grid-benchmark-repeats-20260909.service`
(invocation `bb7c37711b4347ef82359ea25bac6172`) from the frozen
`nvarc_uno_grid_benchmark_repeats_20260909_prepared` bundle. Root verified all
nine manifest files and independently ran the two focused repetition tests
and 21 dashboard tests before dispatch.

There are eight separate engine loads: AR/Uno/Uno/AR at concurrency 1 and
Uno/AR/AR/Uno at concurrency 15. Each engine runs one excluded warm-up plus
three measured repetitions of the same 15 synthetic prompts. Prompt prefix
cache stays warm; CUDA-event instrumentation is enabled and may affect wall
time. These are instrumented warm-cache measurements, not direct cold
competition throughput. Outputs, EOS/caps, and each timing repetition are retained.

`/media/jcole75/8T/arc2026-runs/nvarc_uno_grid_benchmark_repeats_20260909_ROOT_LAUNCH.json`
records the exact command and manifest hash. The separate output directory
is `nvarc_uno_grid_benchmark_repeats_20260909`; dispatch is not completion.

## Warm order-balanced repeat completed

The separate ABBA (c1) / BAAB (c15) repeat completed eight resident-engine cases, each with one excluded warm-up and three measured generations. Independent reconstruction from all raw results verified 360/360 measured synthetic outputs, no output caps, and exact aggregate agreement.

| Concurrency | AR mean generation | Uno mean generation | AR / Uno |
|---|---:|---:|---:|
| 1 | 13.302 s | 9.578 s | 1.389x |
| 15 | 1.288 s | 1.135 s | 1.135x |

These are instrumented warm-cache synthetic-grid timings on the local RTX 3090. They exclude engine loading and TTT, and are not an ARC score or an end-to-end NVARC speedup. The large first-run versus warm-run differences combine cache, initialization, and instrumentation conditions. The modest c15 gain is the relevant measured decoder benefit so far.

[Independent audit](/media/jcole75/8T/arc2026-runs/nvarc_uno_grid_benchmark_repeats_20260909/AUDIT_REPORT.md) and [machine receipt](/media/jcole75/8T/arc2026-runs/nvarc_uno_grid_benchmark_repeats_20260909/AUDIT_RECEIPT.json).
