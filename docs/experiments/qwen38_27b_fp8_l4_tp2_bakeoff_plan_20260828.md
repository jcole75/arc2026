# Qwen3.8-27B FP8 L4 TP bakeoff plan

## Decision target

Determine whether the official FP8 model served by vLLM over two L4s is a
better Kaggle production backend than the current four independent one-L4
Q4_K_XL llama.cpp servers. Throughput alone cannot promote a backend: it must
preserve ARC candidate quality and the tool/reasoning protocol.

## Frozen model and runtime

- Model: `Qwen/Qwen3.8-27B-FP8`
- Hugging Face revision: `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
- Published repository size: 30.9 GB
- Quantization: official fine-grained FP8, block size 128
- Runtime image: `vllm/vllm-openai:v0.27.1`
- Runtime image digest: `sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967`
- Rental provider: Vast.ai only; do not launch a GCP instance for this bakeoff
- Account credit at the initial 2026-08-28 offer snapshot: `$9.6230296654`
- Active Vast instances at the snapshot: zero
- Initial offer shape: one verified, rentable 2xL4 machine
- Snapshot offer: ID `41125485`, 2x23,034 MiB L4, CUDA 13.2,
  `$0.6185185185/hour`, reliability `0.9771271`, Utah, US
- Hard first-stage lifetime: 3,600 seconds, with a local watchdog and remote
  API cleanup that destroy the exact instance at the deadline

The first stage costs about `$0.62` before storage/bandwidth. At the snapshot
price, the `$5/day` authorization permits at most about 8.08 instance-hours.
The launcher must calculate the remaining daily allowance immediately before
renting and set a shorter destruction deadline if earlier stages have already
spent part of it. Offer IDs and prices are ephemeral and must be revalidated;
the snapshot is not permission to rent an altered or more expensive machine.

## Initial TP=2 server contract

- `--tensor-parallel-size 2`
- `--max-model-len 65536`
- `--max-num-seqs 8`, then 12 only if memory and request health are clean
- `--max-num-batched-tokens 8192`, then 16384 as the isolated throughput arm
- KV cache dtype `auto`
- prefix caching disabled
- MTP/speculative decoding disabled
- `--language-model-only`
- Qwen tool and reasoning parsers enabled
- no pipeline parallelism

MTP was excluded from the original baseline. The executed throughput smoke
subsequently screened it at K=1 with real ARC-shaped requests; the measured
acceptance and throughput evidence is recorded below. Prefix caching remains
disabled.

## Measurements and gates

1. Verify exact model revision, runtime digest, two visible L4s, per-rank memory,
   PCIe topology, server health, and per-request thinking/tool parsing.
2. Run identical seeded ARC-shaped prompts at concurrency 1, 4, 8, and 12.
   Record prompt/decode token rates, p50/p95 latency, running/waiting requests,
   preemptions, HBM, and response hashes.
3. Run the winning low-or-medium staged protocol on a frozen matched subset,
   with solutions unavailable during inference. Record base-training passes,
   accepted consensus coverage/precision, official task macro, and wall time.
4. Promote only if official score is not worse, protocol is clean, and projected
   12-hour Kaggle throughput improves by at least 10% after startup overhead.

If TP=2 passes, two independent TP=2 replicas versus a TP=4 latency control
requires a same-host 4xL4 offer. None was available at the snapshot, so that
stage must wait for a verified offer and receive a fresh cost calculation.
Four one-L4 AWQ replicas remain a separate quality-gated challenger. No Vast
L4 is rented until the ongoing GH200 low/medium algorithm gate identifies which
workload should be benchmarked.

## 2026-08-28 executed evidence and next quality gate

The official FP8 model was loaded successfully under vLLM 0.27.1 on one 2xL4
Vast machine with TP=2 and MTP K=1. The slow 65K-context/concurrency-2 medium
arm timed out both frozen tasks and scored zero; aggregate generation was only
about 34--37 tokens/s. This is a failed serving shape, not evidence that the
model cannot solve the tasks.

The 16K-context/concurrency-8 low-reasoning throughput smoke kept eight
sequences active and delivered about 126--146 aggregate generated tokens/s
(about 16--18 tokens/s per sequence), with KV usage at or below 94% and MTP
acceptance of 85.5%. Its 210-second task caps were deliberately too short for
quality scoring, so it is throughput evidence only.

The next paid arm is frozen as:

- official FP8 revision above, TP=2, MTP K=1
- 16,384-token context, 8 concurrent sequences, 16,384 batched tokens
- code-only `low`, the exact matched 15 tasks / 25 queries
- 900-second primary stage, 300-second label-free runtime recovery
- test inputs delivered in the model prompt but absent from the agent
  workspace; the stopped agent's solver is applied by the host afterward
- the terminal auditor rejects an exact prompted test grid copied either into
  an agent-created workspace file or into any completed tool-call arguments
- plan file:
  `eval_out/vast_qwen38_fp8_mtp1_codeonly_low_promptonly_16k_c8_holdout15_plan_20260829.json`
- plan file SHA256:
  `c8ff7c9cd8bf2da62dd09ce4ae8d3d632f769e31f090af478695d27c5aa4e144`
- canonical plan SHA256:
  `e6b04a2622afac94a1696c6c8deb1e7e803aa44eefaa621896b0309fd2d78572`
- settings SHA256:
  `76deb627957cd556c10a00b8268742e3db593b9a1f6f1d4a6a5d1fd8919b71dd`

At the latest 2026-08-28 account check, no Vast contracts were active, account
credit was `$5.1224930841`, and approximately `$4.8775069159` of the authorized
daily `$5` had already been spent. Therefore this arm must not rent a new
machine until the daily allowance resets. Medium reasoning is a separate
follow-up only if low completes cleanly and the remaining allowance is
sufficient; it is not an automatic escalation.

A later same-day billing reconciliation superseded that snapshot: total
instance charges were `$7.02`, remaining credit was `$2.622906`, and the v1
instance listing still contained zero contracts. The prepared arm therefore
remains deferred. Every future launcher must first pass
`scripts/vast_daily_budget_guard.py` with daily limit 5, an explicit proposed
rental reserve, and `--require-no-active`; a passing balance display alone is
not authorization to rent.

The current matched 13-task GH200 comparison also rules out using training
verification alone as the escalation trigger. Medium produced a
training-passing solver on 13 tasks but only 7 had positive strict score; two
tasks recovered uniquely by xhigh were not both identifiable from a missing
candidate, runtime failure, or precommit/code discrepancy. A later adaptive
low/medium-to-xhigh policy therefore needs an independent label-free confidence
signal (for example repeated-candidate agreement), or must retain a fixed
escalation sample. “Training passed” is not equivalent to “task resolved.”

## 2026-08-29 terminal DFlash2 decision

The pinned DFlash2 challenger was ultimately made runnable and measured on an
identical seeded, three-turn, eight-session ARC-shaped tool workload. The exact
contract was concurrency 8, 1,024 maximum generated tokens per turn, three
rounds, temperature 0, and a 512-token thinking budget. Against the no-DFlash
server, the terminal medians were:

| Backend | Aggregate completion tokens/s | Wall seconds |
| --- | ---: | ---: |
| No DFlash | 100.171 | 159.094 |
| DFlash2 | 93.060 | 172.921 |

DFlash2 therefore delivered only `0.9290x` baseline completion throughput and
`0.9200x` baseline wall throughput. It failed the preregistered 1.10x promotion
gate and is excluded from the initial Kaggle configuration. The response and
token accounting also differed, so this microbenchmark cannot establish equal
quality; the speed failure alone is sufficient to reject promotion.

The immutable decision artifacts are under
`/media/jcole75/8T/arc2026-runs/vast-dflash2-r4-20260829/dflash2`. A later
duplicate bootstrap briefly overwrote four auxiliary bootstrap logs, documented
in `CONTAMINATION_NOTE.json`; the original benchmark JSON, server log,
comparison JSON, terminal status, promotion status, and their recorded hashes
remain the admissible evidence. Do not rerent the same DFlash2 build and flags.

At the 2026-08-29 06:35 CDT budget check, Vast had no active instances, `$1.343594`
account credit, and `$1.279` charged during the local day. That balance is too
small to justify another four-L4 quality arm, and no rental should be created
merely to consume credit.

## 2026-08-29 corrected 16K/c8 quality gate

A later provenance audit found that the first launcher labelled as the MTP-1
16K/c8 easy4 quality gate silently overrode its server and evaluator to
32K/c4 with `medium` reasoning. That run is not evidence for the intended
16K/c8 `low` configuration. The reusable launcher
`scripts/bootstrap_monitor_vast_mtp1_easy4_quality_20260829.sh` now enforces:

- official Qwen3.8-27B-FP8 revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
- TP=2, MTP K=1, 16,384 context, concurrency 8, and 16,384 batched tokens
- `low`, 8,192 primary output tokens, 900-second primary cap
- strict prompt-only test inputs, Landlock isolation, and host-side execution
- frozen easy4 tasks `332f06d7,8f215267,53fb4810,7666fa5d`

After server health, the launcher now reads the exact process command line and
fails before evaluation unless all TP, MTP, context, concurrency, and batched
token settings match that contract. Its corrected source SHA256 is
`c501a67073cb749cd4cd527918a2590a5f567fa076130802f1238305ede6f779`.

The latest account audit found no active Vast instances and only about `$0.40`
of credit. The corrected gate is therefore prepared but deliberately not
launched. After a refill, it is the first bounded paid experiment; do not
repeat the mislabeled 32K/c4 arm or the failed DFlash2 configuration.
Its machine-readable plan is
`docs/experiments/vast_qwen38_fp8_mtp1_16k_c8_low_easy4_plan_20260829.json`
with SHA256
`d63736dc8301630c518e9f150f77e804ab06bf45d6fe59824a66d0776a446bb1`.
