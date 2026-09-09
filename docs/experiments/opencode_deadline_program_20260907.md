# Decision deadline: 7 p.m. Central, September 7

User deadline: 2026-09-08 00:00 UTC. Keep the full 87.5% public-evaluation and 2x runtime goal intact. Tonight's material-progress gate remains at least 6/15 official-equivalent top-2 on the frozen public-evaluation iteration panel within 1388.45 startup-inclusive seconds. Training results and short token-throughput measurements do not establish this gate.

Current priorities:
1. Finish corrected 9B/27B text/image training comparisons: clean pseudocode prompt; no grid-answer placeholder; explicit palette; final code contract; 32px separate boards; 24576 thinking, 32768 analysis output and 16384 code output allowances, bounded wall time. Freeze all policies before scoring.
2. Use Vast instance 50192591 (4 L4s) to reproduce and repair runtime, throughput and sandbox issues while GH200 runs. User explicitly lifted the earlier rental cap and authorized as much Vast L4 time as needed. Current total rate including 150GB disk: approximately $1.3772/hour. Downloads go directly to the rental, not workstation root.
3. Promote only promising training candidates to a frozen public-eval15 run; preserve enough time for confirmation and L4 feasibility. Stop expanding low-signal branches. Existing GRPO/KD work remains part of the overall goal, but new training must have a credible path to useful validation before the deadline.
4. Report actual scores, startup-inclusive time, uncertainty and failures by the deadline. Do not claim material progress from a protocol repair alone.

The original capped visual pilot is preserved: 9B images 2/15 in 507.10s, text 1/15 in 419.87s, both on public-training tasks with heavy truncation. Its 27B arms were superseded before inference after the user requested more room and other fixes. They are not scored failures.

Vast execution preflight: native Bubblewrap fails with namespace permission denied on this rental; existing PRoot path passes a real train-verification plus held-out synthetic query execution. The current two-pass runner now supports explicit PRoot configuration and round-robin replica endpoints. Frozen L4 experiment uses the same 15 label-stripped training tasks, four independent 9B Q4_K_XL replicas, four slots per GPU, 65,536 context per slot, 15 simultaneous tasks, and 1380 seconds including server startup. Model download time is separately setup time. Source hashes and launch controls are in eval_out/vast_l4_deadline_20260907/bundle. Runner PID 1852 waits for exact model size and SHA256 before loading; observer archives and scores locally. No result is claimed before completion.

At 19:30 UTC all four L4s were actively decoding at 94–96% utilization, approximately 29 output tokens/s per request on GPU 0 with four concurrent requests. Exact 9B SHA verified, server readiness in 30.39s, approximately 70 additional seconds of first-request initialization before steady decoding. CUDA cache activity suggests lazy compilation but no profiler trace proves the cause. This delay is included in the run clock; throughput is preliminary and not a solve-rate result. 27B download resumed under PID 2956.

Serving parity audit: the first L4 run inherits llama.cpp min_p=0.05, visible in its /slots response, while the direct-call payload specified only temperature/top-p/top-k. New direct-call source now explicitly sets min_p=0.0, with a request regression assertion. Existing frozen GH200/L4 bundles are unchanged. Thus the current L4/GH200 comparison has both quantization/backend and sampling differences; it is a feasibility measurement, not an isolated hardware causal comparison. The next frozen comparison must use explicit matching sampler settings.

At 19:40 UTC the Vast 9B experiment remained active at 94–98% GPU utilization with two completed correct training-query predictions. Next queued experiment PID 3813: 27B Q4_K_XL, two model replicas spread over GPU groups [0,1] and [2,3], layer split, eight slots per replica and 65,536 context per slot; c15 over the same training tasks, 1380s startup-inclusive budget, explicit min_p=0. This tests whether sharing a larger model across pairs of L4s permits useful batching. It has not yet started or demonstrated a throughput improvement. Guard requires prior TERMINAL plus empty GPU process list before model loading. Weights verified against exact pinned SHA256.

Critical L4 diagnostic finding at 19:44 UTC: non-streaming HTTP timeouts discard all generated reasoning. Confirmed in 4258a5f9 and a04b2602: each pseudocode record has zero reasoning characters, TimeoutError, and no usage; the subsequent code pass received no prior analysis. Their server logs show active generation, so this is lost work, not no reasoning. Stopped only owned pipeline PID 2800 under runner 1852; parent archived failure and stopped its servers. Preserve this as an invalid-method diagnostic, not a final score.

Added opt-in SSE streaming to direct stages: incremental reasoning/content survive a socket or wall timeout; interrupted usage is explicitly incomplete rather than invented. A real HTTP timeout regression test verifies preserved text. Replaced queued 27B rental run before inference with frozen streamed version (PID 4295); it uses two two-L4 replicas, eight slots each, and all15 tasks. Both model replicas fit at approximately 20GB per GPU during loading. These changes must be carried into subsequent integrated public-eval candidates.

At20:01UTC the corrected L4 streaming run had retained reasoning for14interrupted analysis calls (roughly11k–17k characters each), proving the client-side loss fix on real generations. Initial subsequent code passes include additional training-verifier passes. Final score pending. Dashboard marks recorded token totals as lower bounds when usage is missing at interrupted stream termination.

Parallel setup on Vast: vLLM0.27.1 installation PID5408 and exact pinned unsloth/Qwen3.8-27B-NVFP4 download PID5748 (revision57926baca9a82b4d6906b43f2750d55315f5b10f,23.44GB includingMTP). All downloads remain remote. Source inspection confirms compressed-tensors NVFP4 minimum capability75 plus Marlin fallback dispatch; actual L4 runtime still requires a smoke test. Corrected four-replica9B streaming rerun PID5845 queued behind the active27B L4 run, keeping inference scheduled while setup proceeds.

### 20:24 UTC: executable fallback diagnostic and live L4 queue

The fresh original OpenCode fallback on the three training-verifier failures from the frozen 27B image pass completed in 784.02 startup-inclusive seconds. It rescued `712bf12e` (313.7 solver seconds), but `39e1d7f9` and `42a15761` both reached the 700-second solver limit with unchanged stubs. Their saved traces show prolonged hypothesis exploration; the latter also spent output on a conversation-compaction summary. This is a delivery failure as well as unresolved inference, not a Python execution regression. The combined training coverage is 13/15, but these separately launched timings do not establish an integrated cascade speed result.

The matched source-initialized fallback (PID 3206705) has now started on GH200. It receives only the visual pass's Python source, with training-only verification. Selection, seed, concurrency and solver budget match the fresh diagnostic. The dashboard automatically switches to this active variant and retains separate task-detail provenance and archived results.

The corrected Vast 9B streaming run remains live (PID 5845); the 27B NVFP4 vLLM compatibility and synthetic-throughput smoke (PID 7167) is queued behind its terminal receipt. A finite read-only observer now archives the smoke and checks the actual remote PID, independently of its state files. The dashboard exposes its queued/running/completed state. This benchmark measures backend throughput only and is not an ARC score.

### 20:28 UTC: L4 completion and backend repair

Corrected 9B streaming completed all 15 training tasks at 5/15 official-equivalent top-1/top-2 in 1203.29 startup-inclusive seconds (14.96 task points/hour). Nine delivered complete source; six timed out during code generation. Inspection shows those six spent substantial output on comments/docstrings containing further hypothesis exploration, despite thinking being disabled. A six-task handoff replay is queued behind vLLM v2 using the saved original code prompts plus an executable-statements-only formatting instruction, no new query labels, seed 20260910 and the same 360-second code allowance. It uses concurrency six rather than fifteen, so any improvement cannot be attributed to the prompt alone; it is a delivery diagnostic, not an end-to-end speed result. Remote queue PID 11919.

The initial vLLM 0.27.1 smoke failed before model load because FlashInfer's `fd_exchange.py` evaluated `array.array[int]` under Python 3.10. Added postponed annotation evaluation only, backed up the original file, and recorded both hashes in `/workspace/arc-vllm-setup/PY310_PATCH.json`. The FlashInfer import then passed. Fresh smoke v2 (PID 9988) advanced through model loading and memory profiling on all four L4s. Actual serving and throughput remain unverified until its benchmark completes. Original failure artifacts are preserved separately.

### 20:34 UTC: integrated cascade started

The source-initialized fallback rescued 2/3 training queries in 447.93 startup-inclusive seconds, versus fresh fallback 1/3 in 784.02 seconds. All three source-initialized candidates passed training verification; one failed its unseen training-set query. Combined separately with the visual phase, coverage is 14/15. This motivated a frozen integrated 15-training-task cascade: visual induction gets at most 800 seconds including server startup; original executable OpenCode receives only training-verifier failures and any available candidate source, using the remainder of a single 1380-second total budget. Seeds 20260910/20260911, maximum concurrency15, no query labels in inference. GH200 PID3214246 verified live, archive observer active. This is the end-to-end training gate before another public evaluation.

Vast vLLM v2 passed the import repair but failed JIT compilation because `ninja` was installed in its virtualenv yet missing from PATH. V3 prepends that virtualenv bin directory, preserves both earlier failures, and waits behind the live six-task code replay. V3 queue PID12747. No hardware performance conclusion follows from either setup failure.

### 20:36 UTC: code replay did not rescue failures

The six-task 9B handoff replay finished in 368.51 startup-inclusive seconds, with zero training-verifier passes. The executable-only formatting request is not promoted. This removes a tempting but unsupported prompt-only explanation for the L4 score gap; preserved partial reasoning and extra code-delivery capacity were insufficient on this subset. The PATH-corrected vLLM smoke is next in the live queue.

Cascade accounting now includes the refinement generation once per task even when its records repeat across multiple queries. A regression test covers that duplication case. Dashboard detail exposes both the visual prompt/trace and executable refinement prompt/trace; inference remains frozen and untouched.

### 20:39 UTC: evaluation preparation and startup evidence

Prepared and uploaded `opencode_visual_cascade_eval15_20260907/bundle`, but did not dispatch it yet. It uses byte-identical cascade policy source and the previously fixed public-evaluation15 panel (19 prompt-only query inputs); no query outputs were included. The training cascade has entered generation, with measured server startup 288.45 seconds. This substantial cold compile/warmup cost remains inside its 1380-second budget and must not be silently excluded from comparisons.

Vast vLLM v3 is still in kernel compilation: actual `ninja`/`nvcc` processes were observed while the workers waited. Shared-memory availability is 50 GiB, almost entirely free. A quiet log alone is not a stalled-run diagnosis; the current process is retained while its bounded startup test continues.

### 20:42 UTC: L4 vLLM serving and matched graph benchmark

VLLM v3 reached HTTP readiness and completed its first 512-token request. Its 63.74-second latency (8.03 output tokens/s) includes first-request kernel compilation and is not steady-state throughput. The four L4s negotiate PCIe Gen4 x16; GPU0/1 communicate across PHB and other pairs across same-NUMA host bridges. Logs confirm Marlin weight-only NVFP4 kernels (no native L4 FP4 compute) and PYNCCL all-reduce because custom all-reduce is unavailable across more than two PCIe-only GPUs. These are observed backend constraints, not inferred from low ARC scores.

A matched compilation/CUDA-graph smoke is queued after v3 terminal (PID16107). Same model, TP4, cache allocation, sampling and synthetic prompt; default compilation replaces enforce-eager, with a repeated concurrency1 sample after batch tests to separate cold-request warmup. A 900-second startup allowance permits cold compilation; startup remains recorded, not hidden. No ARC model/prompt policy is promoted from synthetic throughput alone.

V3 eager synthetic benchmark completed: concurrency1 = 512 tokens /63.74s =8.03 tok/s (cold JIT); concurrency4 =2048/42.42s =48.28 aggregate tok/s; concurrency15 =7680/36.70s =209.27 aggregate tok/s. The last is roughly13.95 tok/s per request on this short prompt. This establishes working L4 NVFP4 serving and a concrete throughput baseline, but long ARC contexts and startup-inclusive solve rates still need measurement. Compiled/CUDA-graph comparison is now active.

### 20:47 UTC: full L4 visual confirmation queued

Queued the frozen15 public-training visual pseudocode/code arm on compiled vLLM TP4 NVFP4 (PID18342), following the synthetic graph benchmark. Same task panel, seed20260910, 32-pixel separate board images and concurrency15 as GH200 visual v2, with a 1380-second startup-inclusive limit. Python runs in the verified PRoot executor on Vast; query labels stay local. This is the actual ARC workload check needed before interpreting short-prompt throughput as solver efficiency. Its archive observer and dashboard task details are active.

The integrated GH200 cascade completed its visual phase at 8/15 query solves and routes seven training-verifier failures to seeded executable refinement. The dashboard now distinguishes refining tasks from completed tasks while displaying their current candidate scores. Inference configuration has not changed mid-run.

### 20:51 UTC: compiled L4 benchmark and public-eval queue

Compiled/CUDA-graph vLLM completed the synthetic benchmark: concurrency1 cold request34.62 tok/s; concurrency4 aggregate82.93 tok/s; concurrency15 aggregate276.67 tok/s; repeated warm concurrency1 44.81 tok/s. At concurrency15, throughput improved32.2% over eager's209.27 tok/s (same model, TP4, sampling and short prompt). Cold-start and compilation costs are retained in STARTED/READY receipts. This is a successful backend fix, not yet an ARC score improvement.

The full L4 visual ARC training15 run has begun startup (PID18342). GH200 integrated training coverage reached10/15 with two refinements unresolved. Queued the already frozen identical public-eval15 cascade (PID3224212) behind training completion; this is a validation attempt, not a promotion or a claim that the score gate has passed. All evaluation query labels remain local. The dashboard has a separate public-evaluation route and observer.

### 20:55 UTC: regression audit and next controlled arm

The integrated training cascade finished11/15 in1038.62s, including288.45s startup. All visual analysis/code calls ended normally (`finish_reason=stop`), so the regression from the earlier12/15 visual run cannot be blamed on time truncation. The code-input type instruction, streaming, and batch-dependent sampling differ; same seed did not produce identical reasoning. No single causal attribution is established.

The executable prompt says to run only tests.py, discouraging programmatic inspection of training examples. A separate matched training arm now permits Python inspection of training examples and hypothesis testing while keeping tests.py unchanged and preserving strict host-only test-input execution. Queued PID3227771 after public evaluation. Same seed20260909, 15-task panel, concurrency15 and reserved-delivery budget as the earlier13/15 original-code canary. Only this optional prompt permission changes; active/frozen runs retain their original instructions. This tests whether computational inspection can reduce long manual grid analysis.

### 20:59 UTC: official9B vLLM staging

Started a direct-to-Vast download of official `Qwen/Qwen3.5-9B`, pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (19.33GB selected files). LFS weight hashes and file sizes are checked before DOWNLOAD_VERIFIED is written; the workstation stores only the manifest and scripts. Download PID21696. No unverified community quantization was selected.

Queued a single-L4 vLLM dynamic-FP8 compatibility/throughput smoke (PID21735) after the active27B visual ARC run. Concurrency1/4/15 plus warm1, 4GiB KV cache, no MTP assumption for this checkpoint. This tests whether the smaller model can benefit from the repaired compiled backend and denser batching; it is not yet a score or a claim that15 full-length contexts fit. A read-only observer archives exact commands and results.

The existing v42 outer-AIRV implementation already provides unbounded sample cycles, geometric/color-encoding diversity, and training-unverified-first worker refill. Its model revision matches the official9B checkpoint now being staged. Reuse that scheduler after FP8 compatibility is established; do not infer a new solve rate from short-prompt batching alone. The official9B config declares one MTP hidden layer, which makes speculative decoding a subsequent measurable option; the first FP8 smoke deliberately isolates compatibility without it.

Dashboard cleanup: active L4 and public-evaluation tables now move above completed residual diagnostics. Several older fixed sections labeled “Current” are relabeled “Recorded”; their results remain available. The queued training-inspection arm has a distinct task-detail route and will replace the canary panel only when it actually starts.

### Persistent training-REPL prototype

Added optional `--training-repl` mode with `scripts/arc_training_repl.py`. It exposes a task-local persistent Python namespace initialized only from training pairs, retains imports/arrays across cells, records commands/results, limits returned text, and rejects a workspace containing query inputs. The process inherits the agent sandbox/process group and has an idle expiry. Query inputs remain prompt-only and host-executed. This is an RLM-inspired data-inspection primitive, not recursive model delegation or a claim of full RLM implementation.

Local tests verify persistence, recovery after a cell error, bounded output, and rejection of query-containing fixtures. Optional harness wiring is implemented with a source-hash receipt; no active or already frozen run was modified. Model-backed validation is still required before promotion.

### 21:15 UTC: aggregate result audit and deployment projection

The authoritative public-evaluation results remain below the requested quality gate. The original code-only OpenCode control scored **3/15 official-equivalent top-1/top-2** in **1,245.18 seconds** startup-inclusive (2,639,616 reported tokens, concurrency 15). The 27B outer-AIRV run scored **2/15** in **1,369.12 seconds** of candidate time (**1,409.13 seconds** including service startup), with all 30 scheduler slots observed running and no waiting slots. The 27B image-assisted visual run scored **3/15** in **707.25 seconds** (647,024 reported tokens, 291.46 seconds startup). The integrated visual-to-code cascade scored **2/15** in **1,187.16 seconds** (1,285,753 tokens, 291.46 seconds startup; eight interrupted stages have incomplete usage). All four scores were host-side and label-safe; none reaches the six-point iteration gate.

The 4xL4 compiled-vLLM visual arm is the best measured deployment candidate by throughput, but it is still a **training-only** result: **8/15** in **1,172.69 seconds** startup-inclusive, with 111.13 seconds server startup, concurrency 15, and 389,679 recorded tokens (277,207 prompt plus 112,472 completion). It demonstrates that the same 15-item workload can finish in about 19.5 minutes on the rental, but it does not establish an evaluation score. The short synthetic 27B benchmark reached 276.67 completion tokens/s at concurrency 15; the official 9B FP8 smoke reached 303.76 completion tokens/s at concurrency 15 on one L4. These are backend measurements only and should not be converted directly into ARC item or solve rates. The next deployment measurement should run the frozen L4 27B visual policy on the public-evaluation panel; a 20% result in a 20-minute run is a meaningful practical target, but it remains unmeasured.

The currently running matched training-analysis arm provides a useful mechanism check. Its first 12 completed tasks all passed the training verifier, with a median task time of 221.4 seconds; the earlier reserved-delivery control's overlapping tasks had a 298.8-second median. This comparison is provisional because the arms are stochastic and the analysis arm is incomplete. The traces also show the main efficiency problem: long successful tasks spend 85,000--104,000 reasoning characters and 544--594 seconds before writing code, while several successful tasks finish in 28--233 seconds. In the 13/15 reserved control, both failures consumed roughly 830 seconds of analysis and then produced no usable solver source, so the expensive reasoning was not converted into an executable candidate.

The highest-value next change is therefore a matched **REPL-first training-analysis policy**. Preserve the full reasoning budget, but require an early training-only inspection ledger in the persistent REPL (dimensions, palette/background, object/component summaries, and changed-cell relations), then have the model write and verify a first executable hypothesis before continuing open-ended analysis. If the soft checkpoint is missed, allow the existing full-budget path to continue; this avoids imposing an arbitrary tiny reasoning ceiling. The policy should be compared against the current analysis arm on the same c15 training panel, with persistent REPL journals and source-write time recorded. Only after that comparison should it be frozen for public evaluation. This targets the observed failure mode—long unstructured reasoning without source delivery—without exposing query answers or using public-evaluation labels.

For deployment planning, the strongest current portfolio is: (1) the 27B L4 visual policy for a public-evaluation 15-item/20-minute test, (2) the faster visual GH200 policy as the immediate score/time control, and (3) the 9B FP8 backend only after an ARC workload run establishes whether its 303.76-token/s synthetic advantage survives long prompts and improves solves. The original OpenCode control remains the score baseline; outer AIRV has not yet shown a marginal public-evaluation gain over it.

### Historic exact-panel maximum and split audit

The historic exact smallest-15 panel has a fixed challenge hash
`e10d84af5063230654dd9bfbc3ac40f6c59a8bec42bbd6817838137b8dccf8ce` and is
disjoint from the 30-task holdout by task ID. On this exploratory panel, the
best **clean single run** found in the recorded encoding wave was digits
replicate 1 at **6.5/15 (43.33%)** in **2,684.87 seconds**. Lowercase replicate
1 reached **7.5/15 (50%)** in **2,927.06 seconds**, but its production-protocol
audit failed on `2b83f449` and its usage receipt covered only 14 of 15 tasks;
it is qualified historical evidence rather than a promotion candidate.

The largest recorded fixed two-slot result is the predetermined
digits-plus-lowercase composition: **9/15 (60%)** for the clean replicate and
**11/15 (73.33%)** for the qualified replicate. These figures are label-free
two-run first-choice compositions, not an oracle union and not a one-pass
speed result; the qualified replicate inherits the protocol failure above.
Two digits seeds reached **8.5/15 (56.67%)** in the same report. Other
historical composition ceilings do not change this conclusion: a separate-run
v3-plus-original first-slot composition reached 6/15 but its same-clock joint
execution reached only 1/15, and the three-source consensus reached 0/15
top-1 and 2/15 top-2. No clean single-run result above 6.5/15 was found in
the audited exact-panel records.

The contamination check is limited to local manifests and exact serialized
content, not the base model's pretraining. The GRPO/SFT validation16 manifests
have no task-ID overlap with this eval15 or holdout30 and set
`query_labels_in_bundle=false`; the later 27B GRPO receipt lists all 15 eval15
IDs among 31 forbidden IDs and reports an empty exact-content-overlap list.
The current visual and L4 deployment candidates use the unadapted Qwen3.8-27B
base checkpoint, rather than those post-training adapters. This supports the
local split claim but cannot establish anything about upstream model-training
data.

### REPL schema failure found in training traces

Two training-analysis traces (`332efdb3` and `a04b2602`) began with
`for pair in train: inp, out = pair`. The persistent REPL exposes `train` as a
list of dictionaries, so this silently unpacks the keys `"input"` and
`"output"` instead of the grids and can produce misleading dimensions. Other
cells used `pair["input"]` correctly, so this is a concrete prompt/API
ambiguity rather than evidence that every trace was invalid. Future training
analysis must state and demonstrate the schema explicitly, for example
`for pair in train: inp = pair["input"]; out = pair["output"]`, and the REPL
should assert that both values are nested integer grids before analysis. This
is the most actionable current quality fix because it can waste the model's
analysis budget while preserving a superficially plausible ledger; it should
be repaired before a fresh matched comparison, without changing frozen runs.

## 21:46 UTC: training inspection selected; random evaluation running

The matched original reserved-delivery canary scored 13/15 in 982.25 seconds; allowing training-only Python inspection scored 13/15 in 943.48 seconds; the persistent-REPL arm scored 12/15 in 982.86 seconds. All use the same frozen training 15, seed 20260909, c15 and reserve policy. This is one replicate and the modest 4% runtime difference is not a reliable speedup claim. The REPL arm is not promoted. Its traces confirm actual persistent computational inspection, but two tasks initially unpacked dictionary keys rather than grids. A future-only schema example was clarified in the working source; frozen experiment bundles retain their original prompts.

The predeclared selector (largest training 15 top2, then smallest startup-inclusive wall time) selected `allow_training_analysis`. Its exact frozen bundle is `eval_out/opencode_training_inspection_selected_eval15_20260907/bundle`, with `POLICY_SELECTION.json` preserving all training scores and source hashes. GH200 runner 3258619 was verified live at 21:46 UTC. No evaluation result was used in selection.

At the user's request, evaluation now uses `eval_out/opencode_random_eval15_20260907`: uniform sampling without replacement from the 105 public-evaluation tasks remaining after the earlier smallest 15. Seed 202609072127, 15 tasks / 23 queries, no size filtering or redraw. Mean visible-grid cells 3119.53 versus 930.4 in the small panel. This is a new comparison panel, not a claim of historically untouched tasks. Query answers are absent from every inference bundle and scored only by the local observer.

The candidate receives one 1380-second startup-inclusive GH200 budget. Its local dashboard displays official task-macro scores as tasks finish, source provenance, tokens, prompts and outputs. The original-code L4 random-panel control is being preflighted separately; the first two queued versions were stopped before GPU work because review found stale timeout flags and an inadequate canary gate. They must not appear as scored failures. Native OpenCode also requires the Qwen tool-call parser, which was unnecessary for the previous visual direct-chat runs.

## Random-panel candidate completed: 2/15 in 17.81 minutes

Verified 2026-09-07T22:16:32.050608+00:00. The frozen training-inspection candidate completed all 15 tasks / 23 queries on the new uniform random public-evaluation panel. Official-equivalent top-1 and top-2 are both **2/15 (13.33%)**, with **1068.62 seconds (17.81 minutes)** including server startup, concurrency15. Reported tokens are 2,489,562 prompt plus 558,295 completion = 3,047,857 total. Result receipt: `eval_out/opencode_training_inspection_selected_eval15_20260907/RESULT.json`. This misses the requested 40% target. The 13/15 training score did not transfer to this random evaluation panel.

The matched original-code GH200 control remains active on the identical frozen random panel; do not interpret its interim score as final. Native Qwen3.5-9B training15 is queued next, with no pseudocode stage. Its launch receipt corrects stale descriptive wording inherited in the frozen PLAN comparison field; the executable bundle has not been changed.

## 22:40 UTC: matched random control and reserved-delivery implementation fix

Original code with the prior no-tools delivery step completed the identical random panel at **1/15 (6.67%)** in **1,084.28 seconds (18.07 minutes)**. Reported usage was 2,179,680 prompt tokens and 548,406 output tokens, totaling 2,728,086. Training inspection scored 2/15 in 1,068.62 seconds. This one-task difference does not establish a reliable improvement, and neither method reaches 40%.

The training-trace audit identified a concrete delivery failure: the old reserve made a fresh chat request without tools, containing a very large analysis transcript. Failing training cases returned discussion or promises to inspect the workspace instead of source. These calls ended normally, well below their actual 360-second timeout and 8,192-token ceiling.

The fix continues the original OpenCode session with native workspace tools, watches the unchanged training verifier, and permits at most one repair continuation within the original 1,200-second task deadline. Query outputs are never supplied or used as repair feedback. Existing frozen runs remain unchanged. The new matched training bundle is `eval_out/opencode_tool_delivery_training15_20260907/bundle`; runner PID 3300141 waits behind the unchanged visual policy on the random panel. Targeted evaluator, runner, and handoff checks passed 124 tests with one skip.

The dashboard now distinguishes generated source from the pre-created NotImplemented starter file and separately records training verification. Completed displays were recomputed from archived records; official scores are unchanged. The random visual evaluation retains its own provenance and task-detail route.

Vast instance 50192591 became inaccessible over SSH after an optional FlashAttention source build started during the public evaluation. API status alternated between offline and running. This timing does not establish the cause, and no final score is claimed. A reversible stop/start was requested at 22:30–22:31 UTC, retaining the disk; the results remain unavailable.

Replacement instance 50208893 has two verified L4s and is being prepared with binary-only runtimes. Its offered rate was $0.66815/hour before the selected 150 GB disk allocation. The original disk remains allocated for recovery. Temporary empty replacement 50208758 was deleted before any work to invalidate an exposed instance-scoped provisioning key; no experiment data existed there.
