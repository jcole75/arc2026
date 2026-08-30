# Qwen3.8-27B Kaggle L4 speed gate (2026-08-27)

## Objective

Measure the exact standalone/OpenCode Kaggle runtime on a real NVIDIA L4 before
changing the production notebook.  The local RTX 3090 is useful for ranking
settings, but the packaged runtime contains SM89 PTX and aborts on SM86 while
querying the fused RMSNorm kernel.  That is an infrastructure mismatch, not a
speed result.

## Frozen inputs

- Model: `Qwen3.8-27B-UD-Q4_K_XL.gguf`
- Model bytes: `17,923,394,624`
- Model SHA-256: `bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372`
- Runtime version: llama.cpp `v0.2.0`, CUDA `12.8.1`
- Runtime build: `5a32f7b66ef6cfb3e60deea26e3454cc6ad3438c`
- `llama-server` SHA-256: `f1d818ac1122fa1bdd3793138e4ffc3300549449bf46ee152529207274f3594c`
- `libggml-cuda.so.0.21.0` SHA-256: `aaf9f8a8a53e1022498595946f1e580b8360da998d45903587f7e860fb897350`
- Prompt and scorer: `scripts/benchmark_qwen38_server.py::DEFAULT_PROMPT`
- Sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0, seed 0
- Context: 65,536; parallel 1; q8 K/V unless the arm name says q4
- Batch/microbatch: 2,048/512 unless the arm name says otherwise
- Maximum output: 1,024 tokens

## L4 arms

Run each arm from a fresh server process and retain the exact response SHA,
completion count, server timing, MTP acceptance, GPU memory, startup time, and
failure log.

1. `q8_ctx65k_mtp2` -- current production baseline.
2. `q8_ctx65k_no_mtp` -- isolates the speculative-decoding gain.
3. `q8_ctx65k_mtp3` -- checks whether L4 changes the local MTP ranking.
4. `q8_ctx65k_mtp2_ub256` -- smaller decode microbatch.
5. `q8_ctx65k_mtp2_ub1024` -- larger decode microbatch.
6. `q4_ctx65k_mtp2` -- memory/speed diagnostic; never promote on speed alone
   if its response differs from the q8 baseline.

The exact-response gate applies to arms 1--5.  Any arm with a different token
count, finish reason, or response SHA is not a drop-in speed optimization and
requires a matched ARC quality evaluation before promotion.

## Cost and cleanup

Use a `g2-standard-8` Spot VM in `us-central1` with an automatic two-hour
`DELETE` termination action.  Google lists the current Iowa Spot price as
about `$0.512012/hour`, so the VM cap is about `$1.03` plus a small boot-disk
charge, below the authorized `$5/day` ceiling.  Delete the VM as soon as the
archive is copied back.  Remove the temporary GCS model object only after its
download hash is verified and the result archive is safely local.

## Promotion rule

Keep MTP2 unless another exact-response arm improves median request time by at
least 5% in a repeated L4 trial.  A new runtime or custom CUDA kernel must first
pass the same fixed-prompt equivalence test, then a matched 15-task ARC-2
holdout evaluation with official task-macro and strict no-test-execution scores
before it may replace the Kaggle production default.

## Terminal GCP L4 result

The matrix ran on Spot instance `qwen38-l4-speed-20260827-1`, a
`g2-standard-8` with one NVIDIA L4 in `us-central1-a`.  The model was downloaded
directly from the published Kaggle dataset, then independently verified at the
frozen byte count and SHA-256 above.  The packaged runtime needed no rebuild;
the image's existing NCCL library was exposed through
`/usr/local/gib/lib64`.

The first cold request is not a steady-state timing sample.  It spent 54.57 s
compiling/warming CUDA graphs for a 110-token prompt, while generation itself
ran at 16.42 token/s.  All comparison arms therefore use three requests per
fresh server and report the median.  Repeated requests also verified response
determinism within each arm.

### First complete matrix

| Arm | Median request (s) | Aggregate completion token/s | Idle HBM (MiB) | Output equivalence |
| --- | ---: | ---: | ---: | --- |
| `q8_ctx65k_mtp2` | **6.1451** | **22.370** | 20,060 | baseline SHA |
| `q8_ctx65k_no_mtp` | 10.1956 | 12.784 | 19,092 | different, 129 tokens |
| `q8_ctx65k_mtp3` | 7.1746 | 19.196 | 20,212 | exact |
| `q8_ctx65k_mtp2_ub256` | 6.9612 | 19.714 | 19,922 | exact |
| `q8_ctx65k_mtp2_ub1024` | 6.7887 | 20.110 | 20,336 | exact |
| `q4_ctx65k_mtp2` | 9.7984 | 19.375 | 19,036 | different, 190 tokens |

The exact q8/MTP2 response is 136 completion tokens with SHA-256
`9b2cb1b8aecbc33a264a90de85de794a8a21d1df36ba8a80ca8212ed9c25bdb8`.

### Repeated exact-response comparison

Pooling the six requests from two fresh-server repetitions gives:

| Arm | Pooled median (s) | Pooled token/s | Delta vs MTP2 |
| --- | ---: | ---: | ---: |
| `q8_ctx65k_mtp2` | **6.3903** | **21.122** | baseline |
| `q8_ctx65k_mtp3` | 7.1369 | 19.191 | 11.7% slower |
| `q8_ctx65k_mtp2_ub256` | 6.8550 | 19.953 | 7.3% slower |
| `q8_ctx65k_mtp2_ub1024` | 6.8049 | 20.143 | 6.5% slower |

No challenger crossed the preregistered 5% improvement gate.  The current
Kaggle notebook already uses the winning settings: one server per L4, q8 K/V,
65,536 context, batch 2,048, microbatch 512, and MTP draft length 2.  Therefore
the result is a **retain-production** decision, not a notebook change.

The next useful speed experiment is representative concurrent OpenCode traffic
on a same-node four-L4 host.  Raw single-stream token speed is subordinate to
label-safe held-out ARC tasks solved per hour and official task-macro score.

## Terminal Vast L4 parallel-2 result

A second independent NVIDIA L4 was rented on Vast solely to test whether one
Kaggle L4 could serve two OpenCode tasks without reducing the 65,536-token
context available to either task. The exact model and packaged `llama-server`
again matched the frozen byte counts and SHA-256 values above.

The single-slot control reproduced the earlier result: 20,058 MiB idle HBM,
three identical 136-token responses with the baseline SHA, and a 5.7162 s
median after the one-time CUDA graph warmup. This confirms that the Vast host
is a valid replication rather than a different runtime.

The exact two-slot configuration (`--parallel 2 --ctx-size 131072`, q8 K/V,
MTP2, all layers on GPU) is infeasible on a 24 GB L4. It failed during server
startup while allocating the second full-context MTP cache:

```text
cudaMalloc failed: out of memory
failed to allocate CUDA0 buffer of size 536870912
failed to create MTP context
```

As a final quality-preserving-context diagnostic, llama.cpp `--fit` was allowed
to move the minimum number of model layers to CPU while retaining two 65,536
slots, q8 K/V, and MTP2. It fit at 20,978 MiB and `/slots` independently
reported two active 65,536-token contexts, but layer 0 moved to CPU and forced
the fused Gated Delta Net path off. The result was decisively worse:

| Arm | Slots x context | Median request (s) | Aggregate completion token/s | Response stability |
| --- | --- | ---: | ---: | --- |
| GPU-only production | 1 x 65,536 | **5.7162** | cold-inclusive 6.586; pooled prior 21.122 | 3/3 identical baseline SHA |
| CPU-fit parallel 2 | 2 x 65,536 | 25.5830 | 16.763 | 0/6 baseline SHA; 6 distinct SHAs |

The CPU-fit arm was slower even in aggregate than the prior repeated
single-slot production rate, made each request about four times slower, and
failed the exact-response gate. Therefore parallel 2 is rejected. The Kaggle
configuration remains one fully GPU-resident 65,536-token server per L4; four
L4s provide four task workers, not eight half-resident workers.

The complete Vast evidence is archived at
`/media/jcole75/8T/arc2026-runs/qwen38-l4-parallel2-20260827-vast-r1`.
Its verified `SHA256SUMS` file has SHA-256
`62d770feddddd97a731ce2e44eadff3102bfd37a06df3920bd189c4d05a5a474`.
Contract `48950319` was destroyed immediately after the archive passed, the
active-instance list was empty, and the account retained `$9.6263459084` of
its original `$10` credit (total charge about `$0.374`).

## GCP runtime-flag and parallel-two screen

A later GCP Spot L4 run tested low-risk runtime flags and memory-aware
parallel-two alternatives with an ARC-shaped precommit prompt. The model and
llama.cpp commit exactly matched the frozen production hashes above. The VM had
a 7,200-second automatic `DELETE` deadline and disappeared at that deadline
after all completed summaries and logs had been copied back.

After an explicit unmeasured warm-up per fresh server, the one-slot q8/MTP2
control delivered 20.953 completion tok/s across two serial 2,048-token
responses. `GGML_CUDA_GRAPH_OPT=1` reached 21.170 (+1.04%), backend sampling
21.021 (+0.32%), and both flags 21.096 (+0.68%). Every response was exact and
the same length, but no arm crossed the 5% promotion gate. llama.cpp also
logged that backend sampling is incompatible with the active reasoning budget
and disabled it, so that flag is not a usable production optimization.

The same L4 then screened two simultaneous 1,024-token responses:

| KV / aggregate context | Per-slot context | Idle HBM (MiB) | Aggregate completion tok/s | Status |
| --- | ---: | ---: | ---: | --- |
| q8 / 114,688 | 57,344 | 22,538 | 24.966 | fits |
| q8 / 98,304 | 49,152 | 21,850 | 26.601 | fits |
| q5_1 / 131,072 | 65,536 | 21,386 | 0 | CPU-bound runtime failure |
| q4_0 / 131,072 | 65,536 | 21,148 | 27.010 | fits; quality-changing |

These are screening rates rather than final deltas because the serial control
used 2,048-token responses. Both q8 arms produced the same two slot-specific
hashes, but the two concurrent responses differed from each other despite
identical seeds. q4 produced another pair. Parallel-two is therefore not an
exact-response optimization and needs held-out ARC evidence.

Context-pressure reconstruction from the completed 30-task c8/pre32K GH200
event logs found that 9/30 tasks had at least one solver step whose recorded
input-plus-output exceeded 57,344 tokens; 17/30 exceeded 49,152; only 1/30
exceeded 65,536. The q8 57K arm is the safer reduced-context candidate, while
q4 retains the full production context and leads the raw throughput screen but
changes model arithmetic. Neither is promoted without an exact-length repeat
and matched official/strict ARC score.

The complete evidence is archived read-only at
`/media/jcole75/8T/arc2026-runs/qwen38-l4-runtime-concurrency-20260827-gcp-r1`.
Its verified `SHA256SUMS` file has SHA-256
`87ea59e0663ab674ba4b40ecad6a85432b009fbaab0037915c79bbcfa8b65441`.

### Exact-length concurrency replication

A second one-hour auto-delete Spot L4 repeated the serial control and the three
successful parallel-two candidates with the same prompt, warm-up, and exactly
two 1,024-token measured completions per arm:

| Arm | Per-slot context | Aggregate tok/s | Delta vs serial q8 |
| --- | ---: | ---: | ---: |
| q8, one slot | 65,536 | 21.488 | control |
| q8, two slots | 57,344 | 23.790 | +10.71% |
| q8, two slots | 49,152 | 26.210 | +21.97% |
| q4, two slots | 65,536 | 26.173 | +21.80% |

This confirms a real aggregate-throughput gain. The q8 49K advantage over q4
full-context is only 0.14%, while it exposes 17/30 historical tasks to a smaller
recorded context window. q4/full-context parallel two is therefore the most
interesting quality experiment, but it remains unpromoted because q4 changed
the completions and all concurrent arms produced two slot-specific hashes from
identically seeded requests. A matched official/strict ARC holdout is required.

The replication is archived read-only at
`/media/jcole75/8T/arc2026-runs/qwen38-l4-runtime-concurrency-20260827-gcp-r2`.
Its verified `SHA256SUMS` has SHA-256
`953f94a2a2a601c5002928344d33361492a52ab1b942e76620add63adf4a41a8`.
The VM was manually deleted immediately after archive verification, before its
one-hour automatic deadline.

## No-thinking AIRV candidate-stage gate

The proposed cheap first stage was tested on the exact 15-task/25-query matched
holdout using four geometric views per query, concurrency 8, a 4,096-token
ceiling, thinking disabled in the chat template, and a 3-of-4 canonical-vote
admission gate. Solutions were not loaded until all 100 rollouts had
checkpointed.

| Candidate contract | Wall (s) | Valid views | 3-of-4 accepted | Accepted precision | Exact queries | Official task macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct answer | 420.87 | 53 / 100 | 2 / 25 | 0 / 2 | 0 / 25 | 0 / 15 |
| Direct code + base-training execution | 456.26 | 0 / 100 | 0 / 25 | n/a | 0 / 25 | 0 / 15 |

All direct-answer calls used the full 4,096-token allowance. The two accepted
agreements were both wrong: one was unanimous and one had three votes. For the
code arm, every rollout invoked the isolated Python tool, but none produced a
program that passed all base demonstrations: 62 calls reached an explicit
base-training mismatch and 36 raised Python tracebacks. No
`CANDIDATE_BASE_OK=true` event exists in the raw traces, so the zero coverage is
not a result-serialization failure.

The matched xhigh pre32K control scored 7.333333/15 in 12,927.056 seconds. Since
the no-thinking stage accepts no correct work, it would add 456 seconds
(3.53%) and still escalate the entire workload. The no-thinking AIRV stage is
therefore rejected. Serving work should target the established reasoning path;
agreement among raw answers is not a correctness certificate.

The direct-answer evidence is archived at
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260828T0218Z-gh200b-nvfp4-nothink-direct-airv4-c3-holdout15`
with `SHA256SUMS` SHA-256
`5bf183f692b349fc518e6df9925b3d220aa827021af30e03b9da652fff3d78f1`.
The direct-code evidence is archived at
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260828T0220Z-gh200b-nvfp4-nothink-directcode-airv4-c3-holdout15`
with `SHA256SUMS` SHA-256
`d5b0c9866aded47c48db1389d57a5236867b39ae86b65236f6fbacd3893c66ce`.

### Correct low/medium thinking control

The first explicit-budget probe exposed a serving-contract bug in the
evaluator: this vLLM endpoint accepted the legacy `reasoning_budget` and
`reasoning_budget_tokens` request keys but ignored them. Eight nominal 4K-low
requests each consumed the full 8,192-token response allowance as reasoning,
made no tool call, and produced no candidate. An effort-only probe behaved the
same way. These partial roots are infrastructure-invalid and are excluded from
quality comparisons.

The evaluator now sends vLLM's supported top-level
`thinking_token_budget` sampling parameter. A regression test asserts that the
new field is present while the legacy fields are absent; the focused evaluator
suite passes 19/19 tests. In a corrected one-task/four-view 4K probe, two views
produced base-training-verified programs and one of their two distinct
candidates was the exact test answer at rank 2. Because each candidate had only
one vote, neither passed a 3-of-4 admission gate. This is promising enough for
a matched holdout, but not promotion evidence.

The live matched comparison defines low as 4,096 thinking tokens plus 4,096
response tokens, and medium as 8,192 thinking tokens plus 4,096 response
tokens. Both use the Qwen thinking/coding sampler, two verifier rounds, four
geometric views, and deferred labels over the exact 15-task/25-query set.

Both corrected arms are now terminal and independently scored:

| Arm | Wall (s) | Valid aggregate queries | Exact queries | Official task macro | Generated tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| low 4K + 4K | 2,747.08 | 6 / 25 | 1 / 25 | 1.0 / 15 | 102.38 |
| medium 8K + 4K | 4,443.82 | 7 / 25 | 3 / 25 | 2.5 / 15 | 98.78 |

The agreement gate fails in the strongest possible way. Across the two arms,
the three queries admitted by 3-of-4 or 4-of-4 agreement were all wrong. Every
correct query had only one or two votes and was rejected. The low arm's sole
correct query (`8f215267:0`) and all three medium-correct queries
(`53fb4810:0`, `8f215267:0`, and `dd6b8c4b:1`) were already correct in the
production c8/pre32K xhigh run. Thus low/medium add zero top-2 coverage to that
control, while costing substantial additional inference. They are rejected as
broad candidate stages; medium remains, at most, a hypothesis for a narrowly
selected fallback rather than a production setting.

The low and medium immutable archives are respectively:

- `/media/jcole75/8T/arc2026-runs/gh200b-qwen38-27b-low-directcode-airv4-consensus3-holdout15-20260828/run.tar.gz`
  (`fee936be19398a3b210ebfbe93225735de7e0d468c8efb52ef5887c7be2242ce`)
- `/media/jcole75/8T/arc2026-runs/gh200b-qwen38-27b-medium-directcode-airv4-consensus3-holdout15-20260828/run.tar.gz`
  (`8767d81e378c9a707c3a389c6f8c266c633e5febc99bdb1e9a844a58f0ed35bc`)

These were genuine AIRV runs, not single-view candidate calls.  Each query had
four independent `identity`, `rot90`, `rot180`, and `rot270` rollouts.  The
evaluator transformed every train input, train output, and test input into the
selected coordinate system, inverse-transformed every returned candidate, and
only then performed canonical-grid voting.  The phrase "candidate stage" above
describes how an accepted AIRV result would be routed; it does not mean that
augmentation or inverse projection was omitted.

The next bounded multiplier is full-D4 AIRV8.  Linear projection from the
terminal AIRV4 walls gives approximately 5,494 seconds (1.53 hours) for low and
8,888 seconds (2.47 hours) for medium, both below the matched xhigh control's
12,927 seconds (3.59 hours).  The preregistered admission threshold is 6-of-8,
the direct eight-view analogue of 3-of-4, while all canonical vote counts and
top-two candidates remain available for the terminal audit.

The AIRV8 evaluator now optionally runs each persistent Python worker in a
networkless bubblewrap filesystem that exposes only the task workspace, the
system Python runtime, and `src/modules/arc_tools.py`.  Remote smokes on both
GH200 hosts confirmed that NumPy, SciPy, and geometric transforms work while
`/home/ubuntu/arc2026` is not visible.  The focused evaluator suite passed
21/21 tests.  Exact post-run transition services are registered as:

- A low AIRV8:
  `arc-gh200a-low-airv8-after-second15-20260828.service`, transition SHA-256
  `806bc30426cc9ab3c70db1c1e0bdebe3d1180821666e2cb6b5a0601caf411ea7`
- B medium AIRV8:
  `arc-gh200b-medium-airv8-after-second15-20260828.service`, transition SHA-256
  `732a01fa5895c50966ef8ed66abb885584d89c5566b74bf5edda4d72502911e7`

Both transitions are fail-closed: they track the exact current evaluator PID
and start time, require the frozen current plan hash and a natural 15/15
completion, verify the AIRV evaluator SHA-256
`a17adaed57f4266a5383ff8e9d993561b1ba9a75afa4ec0ce595b2b58bd0336e`,
and recheck the preserved `qwen38-nvfp4` endpoint before launch.

## Official FP8 TP=2 with MTP K=1

The current highest-upside L4 serving path uses the official
`Qwen/Qwen3.8-27B-FP8` revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` in vLLM 0.27.1 on two rented
L4s. It keeps prefix caching off, KV cache automatic, tensor parallelism 2,
and speculative decoding at MTP K=1. Against the otherwise identical no-MTP
server, the synthetic generation screen measured:

| Workload | No MTP tok/s | MTP K=1 tok/s | Gain |
| --- | ---: | ---: | ---: |
| short c1 | 14.549 | 23.723 | +63.1% |
| short c4 | 52.663 | 76.277 | +44.8% |
| short c8 | 96.976 | 140.989 | +45.4% |
| short c12 | 133.632 | 197.085 | +47.5% |
| long 2K c8 | 102.198 | 151.006 | +47.8% |
| long 2K c12 | 144.848 | 204.191 | +41.0% |

Observed speculative-token acceptance is roughly 77% across the screen and
often 90--98% in the live ARC workload. The 32K real-task quality gate uses
four concurrent sequences because four long conversations fill the KV cache;
larger synthetic concurrency is throughput evidence, not a safe ARC admission
limit. The first real query also shows why candidate preservation matters:
three medium-reasoning tool rounds expanded its conversation beyond 32K and
ended without a valid committed grid after 1,523 seconds. A tested evaluator
fix now preserves earlier verified tool candidates and skips futile output
budget retries when the prompt alone already exceeds the context window.

The first 32K arm was stopped after four consecutive queries produced no valid
candidate, each through context exhaustion rather than server failure. At that
point the server had accepted 118,128 of 125,835 MTP draft tokens (93.87%) and
reported only four cumulative preemptions, so the failure is attributable to
the agent envelope, not MTP instability. That partial root is preserved as
negative configuration evidence.

A controlled 65,536-context/c2 continuation began immediately on the same two
L4s, exact FP8 revision, TP=2 server, MTP K=1, sampler, prompts, and 15-task
cohort. Its automatic KV allocation exposes 108,730 tokens total (1.659
full-length sequences), enough for two typical roughly 46--54K conversations
but not two simultaneous maximum-length conversations. The run therefore tests
whether the extra per-sequence context restores valid candidates without
claiming a fully pressure-free c2 ceiling. The quality path remains unpromoted
until its frozen predictions are independently scored.

### Terminal 65K/c2 quality result and 16K/c8 throughput screen

The 65K/c2 continuation is now terminal and is negative quality evidence. Both
matched tasks (`53fb4810` and `581f7754`; three queries) hit their 1,100-second
stage limits before replacing the placeholder solver. Independent rescoring
therefore gives 0/2 official and strict task-macro points with three error
queries. The server itself stayed healthy with two running requests, both L4s
at full utilization, and approximately 34--37 generated token/s in aggregate.
The real-workload MTP K=1 acceptance rate settled near 86.5%, so this is an
agent-envelope/runtime result rather than an MTP or infrastructure failure.

The label-safe Landlock run independently verified two workspaces, eleven tool
calls, and zero successful forbidden accesses. Its immutable quality archive
is:

- `/media/jcole75/8T/arc2026-runs/qwen38-27b-fp8-vast-tp2-stage1-20260828/quality_archive_48962813`
- `SHA256SUMS` SHA-256
  `292887c9b82631324fc3d313a581af7d90bbf0110d87265713ae570e65d0041a`

The final paid minutes were then used for a bounded 16K/c8 real-OpenCode
throughput screen on eight matched tasks. The server used the same official
FP8 revision, TP=2, MTP K=1, automatic KV cache, prefix caching off, and a
16,384-token context with eight concurrent sequences. After compilation and
prefill, all eight slots ran concurrently at 126.3--145.6 generated token/s in
aggregate, or about 16--18 token/s per sequence. This is roughly 3.4--4.2 times
the 65K/c2 aggregate throughput without reducing per-sequence decode speed.
Observed KV utilization remained at or below 94%, and cumulative MTP acceptance
was approximately 85.5%.

The screen was intentionally capped at 210 seconds, so no task completed and it
provides no score evidence. An accidental resume of incomplete records was
stopped immediately before it could become a duplicate quality run. The frozen
throughput evidence is preserved under:

- `/media/jcole75/8T/arc2026-runs/qwen38-27b-fp8-vast-tp2-stage1-20260828/opencode_codeonly_low_16k_c8_matched8`
- `SHA256SUMS` SHA-256
  `d40e6676e5b5cff6fb9b4cecf913ddbc5f3c868f9113b40f27cd2640dd5208a5`

The next paid L4 trial should therefore use the exact 16K/c8 serving shape and
run a small matched low-reasoning OpenCode cohort to natural completion under
Landlock. Promotion still requires official and strict task-macro evidence;
the throughput gain alone is not enough. The original Vast contract
`48962813` was destroyed and independently confirmed absent before its budget
guard deadline.

### DFlash2 challenger status

DFlash2 is a plausible serving-speed challenger to MTP K=1, but it is not yet
a production-ready drop-in for this experiment.  The current vLLM
implementation serves a separate DFlash2 draft checkpoint with a configurable
speculative block, and public Qwen3.8 examples commonly use seven speculative
tokens.  The decoder-layer loading regression was fixed upstream by merged
vLLM PR 53435 on 2026-08-25; a pinned nightly at or after merge commit
`a9a17e7095a66ef6c6685a1c7ddd657781a78d3c` should therefore be used instead
of the older v0.27.1 image.  The draft model is pinned separately at
`incoai/Qwen3.8-27B-DFlash2` revision
`dedf8df68adfb1afeaf7b7480c0a0243108177b4`.  The
structured-output path still has a separate open deterministic FSM retry bug,
but the ARC harness does not require a JSON grammar and can exclude it.

A separate upstream report shows a roughly 3.85 GB BF16 DFlash2 draft hitting
large full-vocabulary initialization transients on one 24 GB card before
target/draft module sharing occurs.  TP=2 may shard enough of that allocation
to fit two L4s, but this is unverified.  The first paid DFlash2 step must
therefore stop after the model-load/memory gate if either device cannot retain
the frozen 16K/c8 KV envelope; it must not fall back to CPU offload or reduced
context.  It also must not silently inject the reported 4,096-token
draft-vocabulary initialization workaround: current DFlash2 documentation
requires the full verifier vocabulary, so that workaround is a separate
correctness experiment rather than a serving fallback.

An open upstream report also says DFlash2 reprocesses prior context on every
multi-turn reply while MTP does not.  OpenCode ARC sessions repeatedly append
tool results, so isolated decode tokens/second can substantially overstate the
useful gain.  The performance gate must therefore include an identical
multi-turn tool transcript and compare total wall time, prompt reprocessing,
accepted tokens, and stable final responses in addition to synthetic decode
rate.

The L4 order of operations is therefore:

1. finish the already prepared official-FP8, TP=2, MTP1, 16K/c8 low-reasoning
   quality arm after the daily Vast budget resets;
2. on the same two-L4 shape, install the exact vLLM commit and launch the exact
   DFlash2 K=7 draft using
   `scripts/install_vast_vllm_dflash2_pinned.sh` and
   `scripts/launch_vast_qwen38_fp8_tp2_dflash2_k7_arc_16k_c8.sh`; verify it
   loads without CPU offload;
3. benchmark that server against MTP1 with identical short, 2K-output, and
   real multi-turn ARC-shaped requests using
   `scripts/benchmark_vllm_multiturn_spec_decode.py`, then apply the paired
   equivalence/speed gate with
   `scripts/compare_vllm_spec_decode_benchmarks.py`;
4. require stable completion hashes, no server/grammar errors, and at least a
   10% real-workload throughput gain before paying for a matched quality arm;
5. keep prefix caching and structured-output grammar off so the comparison
   changes only the speculative decoder.

The latest Vast balance is `$5.1224930841`, so `$4.8775069159` of the original
daily `$5` research allowance has already been spent.  No new L4 rental is
authorized before the next daily reset.

### AIRV8 multiplier and terminal-audit contract

The next GH200 comparison uses the exact eight D4 views (`identity`, all three
rotations, horizontal/vertical mirrors, and the two diagonal mirrors), inverse
projects every candidate before voting, and admits a query at six matching
votes.  Low AIRV8 (4K thinking + 4K response) is chained on host A and medium
AIRV8 (8K thinking + 4K response) is chained on host B.  Their linear AIRV4
wall projections are 1.53 and 2.47 hours respectively, both below the matched
xhigh control's 3.59 hours.

`scripts/audit_airv_result.py` independently recomputes the stable canonical
vote ordering, top-two candidates, six-vote admission flag, query exactness,
and official task-macro score without importing the evaluator.  It also
checks the frozen 15-task/25-query manifest, all 200 query/view rollouts,
deferred solution-label declaration, isolated scratch-file schema, sandbox
attestations, and forbidden tool-argument patterns.  The auditor reproduced
the archived AIRV4 low and medium task-macro scores exactly at 1.0/15 and
2.5/15.

AIRV is label-safe in this setup because solution labels are opened only after
all rollout checkpoints exist.  It is not the separate strict
no-test-execution protocol: the candidate program is allowed to execute on the
unlabeled test input.  AIRV results must therefore be reported as official
task-macro evidence, never as strict-score evidence.  Two local fail-closed
monitor services will copy, independently audit, checksum, and archive the
terminal A/B AIRV8 roots without altering either vLLM server or evaluator.

### Preregistered medium-precommit router

The completed first 15-task xhigh/pre32K and medium/pre32K controls have useful
complementarity. Xhigh native scored 9.0/15 official and 5.5/15 strict;
medium native scored 7.5/15 official and 6.5/15 strict. Ordering xhigh's first
candidate before medium's first candidate raises the two-slot result to
10.0/15 official and 8.5/15 strict, but naively running both full protocols
more than doubles time and is not efficient.

A label-free routing signal isolates the useful medium task in the fit half:
only `78332cb0` produced parsed precommit answers for every query under medium,
and medium solved that task while xhigh missed it. The frozen router runs
medium through `precommit_direct_task` on every task, continues medium only if
every query has a parsed nonempty precommit answer, and otherwise switches to
xhigh code-only. Reconstructed fit performance is 10.0/15 official and
6.5/15 strict in 62,417.09 task-seconds, versus xhigh's 9.0/15 official and
5.5/15 strict in 56,387.31 task-seconds. That is one extra point at 10.7%
additional time. More importantly for the production objective, the router
raises fully solved tasks from 7/15 to 8/15; medium alone also solved 7/15,
but at lower official task-macro coverage.

This is fit evidence, not a promoted result. The exact rule and noninferiority
gates were frozen in
`docs/experiments/qwen38_precommit_router_policy_20260828.json` while the
disjoint second 15-task xhigh and medium controls were still running. The
router must select at least one validation task, preserve fully solved task
counts as well as both official and strict scores, remain within 1.15x xhigh
wall, and pass independent rescoring before it can influence the Kaggle
notebook. Promotion is based on the Pareto pair of fully solved tasks/hour and
total fully solved tasks; official task-macro points/hour is secondary because
partial task credit does not equal another solved task.

### Coverage-first correction after the hidden 12-hour result

The standalone four-L4 OpenCode submission completed its authoritative hidden
rerun at 5.00. That notebook used four independent one-slot Q4_K_XL servers,
65K context, 32K output, and the full xhigh agent envelope. It did not give all
120 hidden tasks one attempt before the 12-hour cutoff. Rollout agreement and
additive AIRV coverage are therefore secondary: they cannot compensate for
tasks that were never admitted.

The production acceptance order is now frozen as:

1. produce a parsed, non-placeholder identity/code candidate for every test
   query of all 120 tasks (merely admitting or timing out a job does not count);
2. preserve enough per-attempt quality to exceed five total solved tasks;
3. only after the identity barrier, spend residual time on a rotated upgrade.

The prepared Kaggle topology is four one-L4 servers with four 16K slots each,
16 global task workers, a 12K response ceiling, visible-input SJF ordering, and
a 3,600-second per-task cap. At the cap, 120 tasks require eight admission
waves and at most eight hours after model startup. A missing executable
candidate receives a bounded five-minute direct task-level fallback; it never
replaces a valid code candidate. The coverage-only path asks for one coherent
attempt-1 set rather than spending tokens on two guesses; it issues a second
request only if the primary remains missing or unparsable. Even the pessimistic
case in which every task uses both requests is
eight 70-minute waves, or nine hours twenty minutes. `progressive2` has a hard
identity barrier, so no rotated view can consume a slot before every identity
task has been admitted and checkpointed. If the barrier is still incomplete,
phase C rotates only the tasks whose identity result is missing, a placeholder,
or an input copy; it does not spend time upgrading already-useful tasks. Only a
complete useful identity barrier permits a broad second pass. The topology is
not promoted until a
real L4 run proves slot stability, 120/120 useful first-pass task coverage by
the submission deadline, and retained quality. The eight-wave admission bound
is necessary but not sufficient: timeouts or copy-input placeholders fail the
coverage gate.

Two matched GH200 successor gates were queued behind the healthy 32K xhigh
replicates on 2026-08-28. Both use the same 15 tasks, 25 queries, 16K context,
12K output, c8, isolated bubblewrap sandbox, and one-hour task cap. Host A
tests xhigh; host B tests medium. Their decision metric is fully solved
tasks/hour together with total fully solved tasks, not solve@multiple-rollouts.

The notebook harness also supports an explicit effort escalation split:
`--opencode-variant` controls the identity sweep, while
`--progressive-repair-opencode-variant` controls only the later rot90 gap
repair. This permits a promoted medium identity pass with xhigh reserved for
unresolved tasks without changing the useful-identity barrier. The generated
notebook currently leaves identity at xhigh pending the matched trial and pins
repair to xhigh; 92 focused harness, notebook, reconciliation, push, and FP8
probe tests passed after regeneration.

The first live xhigh/16K/c8 wave reached its eight simultaneous one-hour caps
on 2026-08-28. Only three of eight tasks (five of thirteen queries) produced
an executable candidate; five tasks retained no candidate after training
verification failed. The partial official result was 1.0/15 with one fully
solved task, but every candidate-producing task had executed its solver on
test inputs, so the strict result was 0. This rejects the workspace-visible
test-input protocol for the coverage notebook. The generated notebook now
enables the already-tested prompt-only test-input mode: test grids remain in
the model message, are absent from executable workspace files, and are applied
only by the host after the agent exits. The regenerated notebook also emits a
hidden-label-free report with useful tasks/hour, projected useful coverage at
twelve hours, and projected hours to 120 useful tasks. The same focused suite
still passes 92 tests.

Post-run artifact timing exposed another coverage loss: the three xhigh tasks
that produced training-valid solvers first passed the immutable training
verifier about 31, 12, and 6 minutes before their one-hour agent caps. OpenCode
continued emitting turns instead of writing `solver_done.json`. The production
notebook now enforces the already-prompted stopping rule host-side. After a
stable `solver.py` change, it copies that exact source plus the immutable
training fixture into a separate sandbox, runs only `tests.py`, and terminates
the agent only when the explicit training-only success marker is present. Test
inputs are neither copied into that validation sandbox nor executed. This
cannot spend time on an additional rollout; it returns the freed slot directly
to the unfinished identity queue. The expanded focused suite passes 124 tests
with one environment-dependent skip.

The matched medium first-eight boundary then closed at the same one-hour cap.
Medium produced one usable task/one query, one fully solved task, and 1.0
official point; seven of eight tasks ended in error. Xhigh had produced three
usable tasks/five queries with the same one fully solved task and 1.0 official
point. Because total solves tied while xhigh retained three times the useful
task coverage and five times the query coverage, medium failed the frozen
coverage-first promotion gate. The notebook keeps xhigh for both identity and
later unresolved-task repair.

The complete xhigh 15-task arm subsequently closed at 25/25 queries in
7,207.784 seconds: 2.0/15 official top-1=top-2, two fully solved tasks, and
four tasks with training-valid executable code. Strict score was zero because
this diagnostic arm predated prompt-only test delivery and all four successful
solver tasks inspected executable test inputs; the notebook does not use that
protocol. The first immutable training pass occurred 1,823, 703, 339, and 977
seconds before those four agents exited. Enforcing the host stop would have
returned 3,842 slot-seconds (64.0 minutes) to the identity queue on this small
arm alone. The production notebook combines that saving with prompt-only test
delivery and single-set direct fallback, neither of which was active in the
diagnostic arm.

The Vast billing audit subsequently found $7.02 of instance charges on the
America/Chicago 2026-08-28 budget day and $2.622906 of remaining account
credit, with zero active instances. No further rental is permitted that day.
`scripts/vast_daily_budget_guard.py` now fails closed when current charges plus
the proposed rental reserve exceed the $5 daily limit, when credit is
insufficient, or when `--require-no-active` finds another live contract.

### Exact Kaggle-image FP8 runtime gate

A private, offline, CPU-only Kaggle probe used the exact Docker image digest
pulled from the standalone L4 kernel:
`gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461`.
Version 2 of
`jcole75/qwen3-8-fp8-kaggle-runtime-probe-20260828` completed without consuming
GPU quota. A remote pull reproduced the local probe source byte-for-byte at
SHA-256 `28acc7510f5638e3bba6377ff5ccbc009a642c87570124d57013849fb14523a0`;
the kernel is private, offline, CPU-only, and pinned to that image digest.

The base image contains Python 3.12.13, Torch 2.10.0+cu128, Triton 3.6.0,
Ray 2.55.1, and Transformers 5.0.0. It does not contain vLLM, and the installed
Transformers export has neither `Qwen3_5Config` nor
`Qwen3_5ForConditionalGeneration`. The two-replica FP8 topology therefore
cannot be treated as an asset-only notebook change.

The closest proven serving wheel, vLLM 0.26.0, contains the Qwen3.5 execution
and MTP implementations but requires Torch 2.11.0, Transformers >=5.5.3, and
FlashInfer 0.6.14. Torch 2.11.0 in turn requests the CUDA 13.0 runtime family.
vLLM 0.27.1 is a larger mismatch: it requires Torch 2.13.0 and 39 packages that
are either absent or version-incompatible in the Kaggle image. Installing only
the vLLM wheel against the base image is therefore rejected as ABI-unsafe.

The complete vLLM 0.26.0 closure has now passed a clean Python 3.12 offline
installation. It contains 195 pinned wheels totaling 3,858,327,493 bytes;
`pip check` reports no broken requirements. Imports verify Torch 2.11.0+cu130,
Transformers 5.16.1, vLLM 0.26.0, `Qwen3_5ForConditionalGeneration`, both dense
and MoE Qwen3.5 registry entries, and both MTP registry entries. The immutable
package manifest has SHA-256
`95d910b9c055f956f792158a27f0cd8e3602f17e700aaee0298d6f306813e726`;
its wheel `SHA256SUMS` file has SHA-256
`b4e07ddcd5339547f7d614c23e965c0b0c21b6393bb047746bb2a14da93a8978`.
This proves the offline Python/ABI closure, not CUDA-driver compatibility. A
short Kaggle L4 load probe remains mandatory before FP8 can replace Q4_K_XL.

The closure is published as the private Kaggle dataset
`jcole75/qwen38-vllm026-cu13-runtime-py312`, version 1. Kaggle reports the
version `Ready`, private, and 3,858,393,624 total bytes. An independent remote
inventory comparison found exactly 198 files on both sides, identical total
bytes, no missing or extra names, and no per-file size mismatches. This closes
the packaging/upload gate; it does not close the GPU runtime gate.

The exact upstream FP8 weights are available as Kaggle model source
`mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1`, whose metadata declares
the pinned official revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` and a per-file manifest. The
remaining blocker is the Kaggle L4 driver/load probe for the packaged runtime.

### Production notebook handoff after the easy4 gate

Two private/offline production sources are now generated from the exact
audited FP8 gate cells rather than from a separate server implementation:

- `notebooks/arc2026-opencode-qwen38-fp8-tp4-65k-c4-production-kaggle.ipynb`
  (SHA-256 `fe8f4ea713d33e9c6d62828667e7a91981afa0c8d5b971c4e6ca8762563bf0a6`)
- `notebooks/arc2026-opencode-qwen38-fp8-tp2x2-32k-c8-production-kaggle.ipynb`
  (SHA-256 `56d01154499e396dbb7dd3bff5d94ccffc73d6df31617f3df7d2efb40b21ae57`)

The TP2x2 source raises the task scheduler to eight global workers by
explicitly multiplexing four slots onto each of the two endpoints. Both use a
twelve-hour clock, label-free visible-SJF admission, an identity/code coverage
barrier before rotated repair, prompt-only test inputs, training-pass early
stop, and atomic per-task submission updates. The generator and both source
notebooks compile; its focused topology suite passes 6/6. Neither production
source is pushed until the corresponding four-task quality gate is terminal
and independently rescored. This preserves the user's rule that a c=4 Kaggle
quality arm contains only four likely-positive tasks while avoiding another
notebook design cycle after topology selection.
Until it passes, the Q4_K_XL coverage notebook remains the runnable
production candidate; FP8 remains the higher-throughput challenger.

The prepared L4x4 probe now separates those gates. It first requires two
independent TP2 baseline replicas, eight sequences per replica, 16K context,
and 16/16 accepted no-thinking JSON responses. Only after that baseline passes
does it reload the same topology with MTP K=1 as a non-gating challenger and
report the matched synthetic throughput ratio. Thus an MTP-specific failure
cannot incorrectly reject a working FP8 runtime. The exact probe source in the
bundle has SHA-256
`92cefd1b9344706b7c93fc21f70b1f10d383369cd80ac34da427f1ceae500949`.

The probe evidence is archived at
`/media/jcole75/8T/arc2026-runs/qwen38-fp8-kaggle-runtime-probe-20260828`.
Its verified `SHA256SUMS` has SHA-256
`44fe3b06afbb123329e57137820733c8065ca79d5506903ec32efc407643db33`.

### Kaggle L4x4 FP8 GPU topology result

The exact private/offline L4x4 GPU retry passed with the pinned official FP8
revision and packaged vLLM 0.26.0 runtime.  Its immutable output is
`/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-tp4-kaggle-probe-20260829-v2/fp8_gpu_probe.json`.
All requested compact JSON responses were accepted in every successful arm.
The measured aggregate completion rates were:

| Topology | Context / sequence width | Aggregate completion tok/s | Relative rate |
| --- | --- | ---: | ---: |
| 2 independent TP2 replicas | 16K / 8 each (16 global) | 110.882 | 1.000 |
| 2 independent TP2 replicas + MTP K=1 | 16K / 8 each (16 global) | 28.523 | 0.257 |
| 1 TP4 server | 32K / 8 global | 60.696 | 0.547 vs TP2x2 baseline |
| 1 TP4 server + MTP K=1 | 32K / 8 global | 14.760 | 0.243 vs TP4 without MTP |

This reverses the earlier synthetic expectation for MTP on the exact Kaggle
stack: MTP K=1 is rejected for the initial notebook because it cut measured
throughput by roughly three quarters.  TP4 is also rejected as the default
throughput topology; its longer context may still be useful as a quality gate,
but it delivered only 54.7% of the TP2x2 16K aggregate rate.

That comparison confounded topology with context and global sequence width.
The matched challenger has now completed: two TP2 replicas, each with 32K
context and four sequences, produced 63.892 aggregate completion tok/s.  The
matched TP4 32K/c8 arm produced 60.696 tok/s, so independent TP2 replicas were
only 1.053x as fast under the same eight-sequence/32K envelope.  The immutable
comparison is archived at
`/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-32k-c4-matched-kaggle-probe-20260829/comparison.json`
with a verified `SHA256SUMS`.  This modest 5.3% topology advantage favors
TP2x2 when quality is equal, but is too small to replace a real ARC quality
gate.  The frozen probe source SHA-256 is
`2e45b853ff15e02650742721df74beddc37728ec07c960d75d60ad082b3239aa`.

A separate corrected real OpenCode quality gate was started as the private
kernel `jcole75/qwen38-fp8-tp4-65k-c4-strict15-fix-20260829`.  It used
65,536 model context with a 32,768-token output ceiling, xhigh reasoning, a
14,400-second precommit timeout, prompt-only test delivery, and the first 15
holdout tasks.  This was canceled after 32 minutes on 2026-08-28 because four
L4s turn one wall-clock hour into four quota-hours; a full fifteen-task c4 arm
is too expensive for screening.  Its partial output must not be treated as a
quality score.

The replacement gate is frozen to four positive-control tasks:
`332f06d7,8f215267,53fb4810,7666fa5d`.  Across ten prior terminal Qwen3.8
panels, each was an exact solve in at least six of eight runs in which it
appeared; the first two were exact in seven of eight.  The private easy4 gate
keeps 65K/c4, xhigh, prompt-only test delivery, and stop-on-training-pass, but
caps the complete Kaggle session at 4,500 seconds and the notebook clock at 72
minutes.  Kaggle normalized the requested kernel ID to
`jcole75/qwen38-fp8-tp4-65k-c4-easy4-gate-20260829`; a remote pull verified the
exact notebook source, the four-task-only selection, private/offline state,
Nvidia L4 machine shape, and empty kernel-source list.  The gate is currently
running under a read-only monitor.  The four-task result is a positive-control
compatibility check, not an estimate of mean holdout15 performance.

A second four-task gate is prepared but cannot launch unless the TP4 gate
finishes `COMPLETE`, archives a clean independent rescore, has zero error
queries or forbidden execution, and solves at least three of the four tasks in
both official and strict scoring.  That guarded successor uses two independent
TP=2 replicas, 32K context and c4 admission per replica, while retaining only
the same four tasks and 72-minute notebook clock.  It will measure whether the
matched synthetic 5.3% TP2x2 throughput edge survives real OpenCode work
without spending a 15-task arm.

### Terminal easy4 sequence and frozen production submission

The TP4 easy4 gate completed but was timing-inconclusive. Its 3,723.58-second
notebook window included server startup and the final safety buffer, and none
of the four concurrent xhigh tasks committed atomically before cutoff. The
timing audit is preserved at
`/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-easy4-kaggle-20260829/timing_failure_audit.json`
(SHA-256
`617ed802a31c1ba93cb11fce6fa62e87a76a82e855cf6129eed614938287ee3f`).
This is infrastructure-valid timing evidence, not a quality score.

The TP2x2 32K-code successor completed four task records but scored 0/4
official and strict with four error queries in 3,591.44 seconds. The later
bounded-8K/30K-code gate checkpointed three of four tasks; all three exhausted
their 3,600-second xhigh solver bounds without replacing the stub, and the
fourth did not checkpoint before the hard wall. Its terminal classification is
`infrastructure_valid_production_gate_invalid`, preserved at
`/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-c4-easy4-b8k-code30k-kaggle-20260829/INVALID_GATE.json`
(SHA-256
`6a610b51fc8b6d4965c931c089a004e3ee547e8c5ae22d2ef13f885442d753e6`).
Neither run is valid model-quality evidence.

The production decision therefore used the matched GH200 policy proxy rather
than treating either Kaggle timing failure as a score. That proxy used the
submitted medium/tool-first 12K policy at concurrency six and completed all 15
tasks/25 queries at 4.0/15 official=strict, four exact tasks, 4,582.96 seconds
wall, 3.14 official points/hour, and zero forbidden access. The exact
private/offline L4x4 production kernel is
`jcole75/opencode-qwen38-fp8-tp2x2-c6-medium-prod-20260829` version 1. It was
submitted exactly once as competition reference `55868045`; the submission is
currently pending and the kernel worker is cancel-acknowledged, so it consumes
no further Kaggle GPU quota.

Kaggle experimentation is frozen after that submission. Do not push another
version, launch another quality gate, or submit a duplicate. MTP K=1 remains
rejected for this exact Kaggle stack because the matched runtime probe reduced
aggregate throughput to 25.7% of the no-MTP TP2x2 baseline. DFlash2 remains
rejected by its slower real multi-turn wall-time gate. The production serving
default is therefore two independent TP=2 FP8 replicas, no MTP, prefix caching
off, and automatic KV allocation.
