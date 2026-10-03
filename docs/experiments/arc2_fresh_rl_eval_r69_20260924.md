# R69: evaluate two accepted updates after the bounded no-signal stop

**Completed September 24 at 12:04:22 UTC.** The complete fresh matched comparison
passed its final pair checks. The two-update adapter did not improve exact solves
or throughput in this run; retain the base as the selected policy.

| Metric | Fresh base | Fresh RL, two accepted updates |
| --- | ---: | ---: |
| Exact top1 / top2 | 11/50 / 11/50 | 10/50 / 10/50 |
| Fully charged seconds | 3,585.178137 | 3,578.731281 |
| Exact correct outputs/hour | 11.04548 | 10.05943 |
| Actually attempted / returned | 50 / 50 | 50 / 50 |
| Written-solver output coverage | 21/50 | 28/50 |
| Independently training-verified coverage | 17/50 | 24/50 |
| Evaluator errors / deadline-skipped outputs | 0 / 0 | 0 / 0 |
| Completed / incomplete model requests | 351 / 46 | 395 / 57 |
| Observed prompt tokens | 7,253,840 | 8,092,720 |
| Observed completion tokens | 2,466,113 | 2,240,371 |
| Observed reasoning tokens | 2,284,154 | 2,067,523 |

Relative to the fresh base, RL gained five outputs, lost six, and shared five.
Both arms passed execution, native-tool and all 30 initial-prompt audits with
matching effective task/system/tool contracts. Both used the same enabled LoRA
export, with the base and trained requests routed as declared. Positive adapter
effect with stable repeated-base controls and a fresh native solver passed in
each arm. The controller exited successfully, wrote its terminal receipt and
removed the owned container; no GPU process remained at the completion check.

The increased training-verified coverage did not translate into more exact
held-out solves. This is one sequential seed on the repeatedly used public
development panel, not evidence of a general regression or a competition score.
Interrupted-generation token accounting remains incomplete, so observed totals
do not establish causal token savings. No optimizer update occurred in R69.
The earlier 9/50 base was not reused.

Final root `RESULT.json` SHA256:
`dae7380fa5b3873c63879e93fb222bd2e6375a8fb1727d42dce502ce79b632f6`.
The unchanged trained `SCORE.json` SHA256 is
`c01080be17f8aceb82987e7782df9875f83efd708ec370f8e87f41eecb3f70e0`;
fresh base `SCORE.json` SHA256 is
`c76282e8965a50090ff1becbd0481b6f6575f95f86e72017daf60387479a2433`.
`POSTRUN_PAIR_REVIEW_20260924T1216Z.json` independently replays both final
execution/capture audits, all 849 forwarded generation requests (452 trained,
397 base), unique 50-output score rows, paired gains/losses, complete coverage,
charged rates and unchanged candidate provenance. This CPU review made zero
generation requests and leaves the original result and receipts untouched.

The next bounded pilot, R70, preserves the accepted second adapter and optimizer
and begins at balanced curriculum position 8 after R67's four retained groups.
Its admission requires this complete comparison and replays the final execution
and actual HTTP policy audits on CPU. At most two further updates are permitted,
with the unchanged four-group bound per update and every existing acceptance
gate. R67 and its stopped groups remain immutable; the adapter is not promoted.

R69 dispatched September 24 **10:04:55 UTC**. The candidate has exactly **two
fully accepted updates**, with the R63 pristine lineage, R64's saved second
adapter and optimizer, and R66's complete post-update recovery. R67 attempted
no additional optimizer update after four groups failed the existing learning
threshold. Its failed STATUS and R68's blocked evaluation remain unchanged.
R69 preserves that bound and evaluates the accepted candidate before further
training. The intended four-update target was not reached.

Remote: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_fresh_rl_eval_r69_20260924`.
Service: `arc2-fresh-rl-eval-r69-20260924.service`; output: `work/compare`.
Prepared bundle: `/media/jcole75/8T/arc2026-runs/arc2_fresh_rl_eval_r69_20260924_prepared`.
Bundle SHA256:
`c0505baad5b18322e3e3ff929ebc7f161be9ec8171eb4adc5a67196b1842fca8`.

Only the new two-update evaluation controller and manifest differ from frozen
R68. Its evaluation request, server, prompt audit, per-arm execution and pair
check functions match R68 exactly, apart from the owned container name prefix.
The trained route and labels explicitly say `fresh-rl-two` and two updates.
No reward, learning threshold, updater, harness, evaluator or sampling was changed.

Admission independently verifies the complete R66/R64/R63 chain, exact saved
adapter and optimizer, R67's original stopped service and specific no-signal
failure, absence of optimizer commands/directories, all four valid skipped groups,
their actual learning-signal calculation and recomputed diagnostics. It verifies
R67's live-effect and native solver receipts and R68's failed, undispatched queue.
Candidate and stopped-pilot evidence hashes are checked again throughout evaluation.

The candidate adapter SHA256 is
`cf2d3b6e7a68dd5546e971c151c86860f5509ce669fa52473ebd798c0b737cb8`;
optimizer SHA256 is
`2c33dca249f87bda1c47b47c0fecd65ecf71c19acc0c143b56e200ee118b15f0`.
The separate byte-identical serving export SHA256 is
`3679dc14ebaa10b4cabe140543574b05ea71828cbba05c10a0744002a4b83d95`.
No old checkpoint74 weights or previously scored base control are substituted.

Before dispatch, 137 focused admission/pilot/evaluation tests passed. The combined
suite passed **189 tests**, including rendering/sampling and 24 dashboard tests.
The broader run exposed an existing test environment leak from the fake pilot;
the test now isolates its environment, with no production or frozen-bundle change.
Remote CPU preflight verified the immutable bundle, all 1,090 actor tasks, holdout30
with 50 outputs, exact accepted candidate, complete no-signal stop, evaluation
namespace and 30 prompt references. It made zero generation requests. R67/R68
were failed with zero PIDs, the GPU had no owner, and no concurrent interactive
research task was active before dispatch. The controller acquired the common
exclusive GPU lock. Startup alone is not native evaluation acceptance.

The trained arm then passed the actual evaluation-backend effect gate at
**10:07:22 UTC**. Its two fixed-text probes showed maximum common logprob
differences of **1.2496538** and **1.3749924**, with one greedy divergence at
token 57. Both repeated-base controls were exactly stable. The fresh native
canary wrote and independently verified its solver, with four complete model
requests, seven native tool calls and 2,736 generated tokens. These gates are
charged, unscored acceptance evidence.

Holdout generation began at **10:07:53 UTC**. The evaluation `LAUNCH_VERIFIED`
receipt at **10:08:10** records 14 completed actual requests, 33 native tools and
90% GPU utilization on `fresh-rl-two`. At 10:12 the trained arm remained active
with 100% GPU utilization and one owned VLLM engine. At that observation, the
fresh base arm had not started and no completed paired efficacy result existed.

`LIVE_EVALUATION_VERIFIED_20260924T101606Z.json` independently checks both stable
base controls, the positive effect and native gate receipts, and all 91 actual
forwarded holdout generation requests present at 10:16:06. Every request used
`fresh-rl-two` and the declared filtered sampling; 70 response captures were
complete at that instant. The GPU was at 100% utilization with its sole owned
engine. This receipt is a live launch check, not completed holdout coverage.

The paired contract remains trained first, then a **fresh base**, each capped at
3,600 fully charged seconds including separate export, server startup, positive
live effect, native solver gate, evaluation and cleanup. Both servers enable LoRA
with the same candidate export; only trained efficacy routes to `fresh-rl-two`.
Both arms use pinned vLLM 0.29, NVFP4/MTP2, qwen3_xml tools/qwen3 reasoning,
40 GiB KV, 262,144 server/65,536 client context, temperature 1, top_p .95/top_k 20,
neutral penalties/xhigh, seed 2026092301/c15, external boards, one answer phase,
default compaction and a fixed September 24 date. Training used unfiltered BF16
without MTP; this evaluation-backend/sampling difference is explicit.

Each arm requires positive live adapter effect with stable repeated-base controls
on the actual evaluation backend and an independently verified native solver
before holdout. Native gates are capped at 600 seconds, charged and unscored.
No optimization runs. The service is bounded to 8,100 seconds. Report full-panel
exact top1/top2, attempted/returned/written/verified coverage, errors/skips,
paired gains/losses, observed tokens and fully charged exact solves/hour.
Preserve individual valid arm evidence and failed-pair annotations if needed.
This is repeatedly used public development evidence, not a competition result.
