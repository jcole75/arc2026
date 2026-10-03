# OpenCode and NVARC ensemble: Kaggle four-L4 audit

Follow-up: [readable notebook integration validation](opencode_inline_validation_20260923.md)
records the subsequent source repairs, quota controls, and exact GPU validation
versions. The status below describes the earlier audit and canary.

Status: implementation review, short physical-L4 serving canary, bounded
four-task ensemble run, and CPU checks of both readable notebooks complete.
The long physical-L4 serving comparison was user-canceled after an unexplained
overrun and has no usable output. Ensemble version 6 physically executed on
four L4s but produced no accepted OpenCode candidate; its original forced-hole
fixture also failed to preserve a real NVARC slot. Both defects are repaired
in the local candidates. A 30-minute, one-task physical-L4 rescue canary
confirmed that the rescue now executes and preserves a real primary slot, but
the model still failed to write a solver and filled no hole. The
exact readable candidates have not been executed end-to-end on L4.

## Scope and reproducibility

The current serving stack is Qwen3.8-27B NVFP4, vLLM 0.27.1/CUDA 13, tensor
parallelism across four L4s, MTP draft length two, a 262,144-token server limit,
and a 65,536-token agent context. The newer staged ensemble uses NVARC Qwen3-4B
step93000 followed by the quick-conclusion OpenCode residual policy. The latest
deployed September 19 bounded diagnostic is a distinct policy and artifact.

The shared `dev` checkout already contained substantial research edits at audit
start. This work preserves them. Runtime and notebook fixes are tested together
without resetting or committing unrelated research.

Dedicated serving kernel:
[OpenCode L4x4 Serving Speed Audit 20260922](https://www.kaggle.com/code/jcole75/opencode-l4x4-serving-speed-audit-20260922).
The provider normalized the requested new slug from its title; the returned
slug was pulled and independently verified rather than uploading a duplicate.
Both remote runtime selectors specify L4x4 (`NvidiaL4` / `nvidiaL4`), the kernel
is private/offline, and its code SHA-256 matches the locally tested source:
`d7fea158876b0953a78bcbe7a3b9cc84b30709f0f29dfb1c1e19ab0cc3b0e26e`.

Evidence directory: `work/opencode-l4-audit-20260922/`.

## Existing physical-L4 evidence, independently retrieved

The September 19 `opencode-public2h-c16-bounded-20260919` server log contains
605 throughput samples. The median generation rate among its 602 active samples
is 358.45 tokens/second. This is a sampled service statistic, not average useful
solver throughput. Peak KV-cache occupancy was 58.5%, no preemption messages
were present, and the final prefix-cache hit statistic was 55.0%. Late-run MTP
acceptance was approximately 65–77%, with mean acceptance lengths around 2.3–2.5.

The same recorded run loaded the model in 124.3 seconds and needed about 616
seconds from server process launch to readiness, in addition to roughly 267
seconds of earlier setup. Most trajectories still failed to write a solver:
the existing terminal report records 36 unchanged stubs among 43 returned task
groups. More generated tokens therefore cannot be equated with more solved ARC
tasks. The prior run's public evaluation score is historical context, not a
score for these changes.

## Research basis for the serving comparison

L4 has 24 GB of GDDR6 memory, 300 GB/s memory bandwidth, and PCIe Gen4
interconnect. Reducing communication and repeated prefill is worth measuring;
a GH200 throughput multiplier is not an adequate model of this machine.
[NVIDIA L4 specifications](https://www.nvidia.com/en-in/data-center/l4/).

vLLM documents a tradeoff between prefill batch size, first-token latency and
decode latency; tensor parallelism can also add synchronization overhead.
The versioned documentation was checked against the installed 0.27.1 runtime
instead of assuming new flags in the latest release were available.
[vLLM 0.27.1 tuning](https://docs.vllm.ai/en/v0.27.1/configuration/optimization/).

Speculative-decoding gains depend on workload and acceptance. Prefix caching
reduces prefill, but does not accelerate generation itself. Consequently the
test records both cold and repeated-prefix traffic, latency, token throughput,
cache and preemption counters, and exact response hashes.
[vLLM speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/),
[prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

## Confirmed fixes

### NVARC attention fallback: confirmed non-square causal-mask defect

The compatibility shim's fallback called PyTorch SDPA with `is_causal=True`
for every causal request. SDPA aligns a non-square mask to the upper left;
FlashAttention 2.1 aligns it to the lower right. In cached decoding, one query
must attend to all preceding keys. The old fallback instead exposed only the
first key. A CPU reproduction with equal query/key vectors and values
`[0, 2, 4, 6]` returned `0` where the correct cached-query result is `3`.

This is a confirmed defect in the fallback, not proof that every previous
NVARC run used it or that it caused a particular leaderboard score. Both shim
copies now implement the lower-right causal and window masks. The common
single-query cached decode uses unmasked SDPA, which has the correct all-keys
semantics and avoids constructing a CUDA mask at every layer/token. Square
causal attention retains native SDPA masking. The physical-L4 numerical canary
passed: the cached all-key result was `3.0` and the two-key local-window result
was `5.0`. The source previously accepted a window-size parameter without
applying the corresponding local mask.
[PyTorch SDPA alignment](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html),
[FlashAttention mask semantics](https://github.com/Dao-AILab/flash-attention#21-change-behavior-of-causal-flag).

The saved four-L4 NVARC log also warns that Unsloth was imported after
Transformers/PEFT, and that the utility mount's xFormers extension cannot load
against Kaggle's Torch/Python build. The current compatibility shim imports
Transformers before Unsloth to patch its changed lazy-module API; `arc_solver.py`
then explicitly requests PyTorch SDPA. The warning identifies a possible NVARC
speed limit, but does not establish that xFormers was used or quantify an
improvement from reordering imports. Changing the import/attention stack would
need a matched L4 correctness and runtime check before it could replace this
working candidate.

### Agent termination races and unnecessary relay/capture overhead

`src/modules/opencode_arc_runner.py` now tolerates a child process group exiting
between polling and a stop signal. A completed solver must not become a harness
failure because its process exited at the same instant. Request-body assembly
uses a mutable buffer, avoiding repeated copies as long prompts arrive in
chunks. Bubblewrap workspaces receive an existing temporary directory and
explicit temporary-directory environment variables.

`scripts/capture_openai_http_traffic.py` batches capture-file flushes at 1 MiB or
250 ms, retains final flush/fsync, and continues forwarding/flushing every
downstream streaming chunk. This reduces capture overhead without intentionally
delaying token delivery. The runner suite passed 57 tests with one skipped;
the HTTP capture suite passed three tests. These CPU checks establish behavior,
not a measured GPU speed improvement.

### Repeated publication work and malformed records

`scripts/opencode_kaggle_publication_20260918.py` previously reread, reparsed,
hashed and rewrote the same cumulative checkpoint on every parent polling tick.
It now caches successful input/output file identities. An unchanged verified
checkpoint avoids those operations. Replacing or modifying either input, or
changing/deleting either destination, forces full revalidation. The monotonic
sequence, hash binding and preservation of committed predictions remain checked
for every changed checkpoint. Malformed record containers or entries are
rejected without losing the last good submission.

The new regressions cover the unchanged fast path, restoration of a missing
destination, and malformed records, alongside the existing torn-write,
multi-query, stale-sequence, legitimate `[[0]]`, deadline and preservation tests.

### Ensemble admission, task budgets, and output provenance

The merger now validates the exact task/query coverage and keep/empty
bookkeeping of a frozen slot report before it can control routing or publication.
Each recorded grid is also bound to the current NVARC baseline. A truncated
report, or an older same-shape report with changed grid values, previously could
erase retained primary answers. Multi-test
records must also carry task-group and shared-transform evidence at the merge
boundary.

A legitimate one-cell zero output is distinguished from the pipeline's identical
placeholder using clean, training-verified host-execution evidence. Slot-fill
statistics track actual accepted candidates, rather than treating every zero
grid as empty. Clean training-verified identity outputs are also retained;
unverified copies and explicit input-copy fallback provenance remain rejected.

Per-task budgets now apply even when the outer scheduler has no finite deadline,
and the adaptive two-pass path receives a bounded copy of the worker arguments.
Resume identities include the task budget and inline-training-prompt setting.
The deployment overlay preserves the frozen solver policy while incorporating
these fixes; it does not transplant the shared checkout's unrelated prompt work.

### Frozen Kaggle launch command incompatibility

An executable packed-command check found that the staged quick-conclusion
ensemble passed `--proot-rlm-bridge` to a promoted runner that did not support
that option. The packed runtime therefore rejected the launch before any
OpenCode work. Restoring the bridge requires the runner parser, evaluator
admission/forwarding, and agent API to agree; merely accepting an unused flag
would not repair it. The donor is the deployed September 19 Kaggle runtime.
The selective compatibility repair now restores all three layers and passes an
actual unpacked-argv/policy smoke. A CPU transport check also exercised a real
PRoot child through the TCP bridge, Unix relay, and fake HTTP server: 5.79
seconds, return code zero, and exactly one counted request. Its 36-file bundle
manifest verified. This supplementary host check ran as UID 1000; the Kaggle
root-environment probe still must pass in the integration run.

`scripts/verify_opencode_kaggle_bundle_20260922.py` extracts the actual archive,
checks its manifest, constructs the notebook's actual runner command, and parses
it against the packed runner in a CPU subprocess. It also checks the agent API
for the requested bridge argument. The new standalone and ensemble artifacts
pass this check; the original ensemble failure is retained in the audit evidence.
The verifier also checks exact archive-manifest coverage and the seven NVARC
`%%writefile` contents against the notebook's independent runtime-hash gate.
A validation-only path mismatch was caught before GPU launch and fixed: the
raw NVARC receipt is read from the shared handoff directory, while OpenCode
diagnostics live in the separate run directory.

The exact repaired ensemble bridge was independently exercised locally too:
6.482 seconds, return code zero, and one budgeted relay request. The probe
function is unchanged by the subsequent path-only fix. Both local bridge
checks are supplementary non-root transport evidence, not Kaggle GPU evidence.

## Serving experiment contract

The original notebook uses a 75-minute code-cell budget, and the push requested
a 76-minute provider execution limit. These were not an upload-to-completion
bound. The saved version ran more than three hours by Kaggle's UI clock without
visible logs or output files, and the user canceled it to avoid further GPU
spend. Its API state was `CANCEL_ACKNOWLEDGED` at 19:37 UTC. A subsequent output
download contained only the literal `[]` log and no result files. The evidence
does not identify whether the delay was provisioning, notebook startup,
execution, or finalization; it provides no measured serving throughput.
The internal budget includes offline setup, model loading, compilation,
warmup, requests and owned-process cleanup. The
four planned arms are TP4/MTP2/batch8192, TP4/no-MTP/batch8192,
TP4/MTP2/batch16384, and two TP2/MTP2/batch8192 replicas. All arms keep the
same weights, quantization, precision, model context limit and sampling.

Each arm uses fixed synthetic grid prompts with 8,192 tokens at concurrency
8 and 16, and 32,768 tokens at concurrency 8. Every measured completion has
exactly 256 generated tokens; truncated requests cannot become speed wins.
Each case requested a cache reset before its first round, followed by a
repeated-prefix round. **The launched first screen did not retain the reset
response, so its first rounds cannot be certified cold.** The analyzer labels
this explicitly. vLLM can return `success:false` while blocks remain held; idle
request gauges alone do not prove the cache was cleared. The benchmark source
now requires a successful bounded reset acknowledgement, and the separate real
request replay also checks idle state and retains reset receipts.
[vLLM reset endpoint](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/entrypoints/serve/dev/cache/api_router.py#L20-L44),
[block-pool reset](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/v1/core/block_pool.py#L763-L797).
Each replica receives
an unmeasured warmup. Requests are deterministic greedy samples and their
response hashes are retained. OMP threads are held at four per server process
throughout this serving screen.

This is a serving screen, not an ARC quality evaluation. Its repetitive
synthetic fixtures, common CPU-thread setting, short generations and sequential
server starts limit generalization. Startup measurements may benefit from OS or
compiler caches populated by earlier arms. Any selected change still needs
representative OpenCode execution and quality validation; no setting is
automatically promoted from tokens/second alone.

The benchmark builder had defined deadline-aware wheel hashing and extraction
overrides but had not inserted them into its generated notebook. The builder
now applies the extraction rewrite and includes those overrides; the in-memory
rebuilt notebook compiles and all eight focused benchmark tests pass. The
already launched version 1 did not contain that repair, so any terminal result
must be interpreted as version 1 evidence.

The replacement private [short L4 canary](https://www.kaggle.com/code/jcole75/opencode-l4-short-canary-20260922)
was pushed at 19:37 UTC with notebook SHA-256
`7d617a1253262cd82ea70c8584aa493cfb8bb7136f8bd11b8972267eb87f0c2c`.
It uses the deadline-aware wheel extraction fix and the supported offline
attention setting. Its single code cell begins a 22-minute wall clock before
all setup, while the Kaggle execution request is 25 minutes. It tests the
exact ensemble attention fallback on CUDA, starts one TP4/MTP2 server, and
requests 32 tokens. This is a cheap correctness/boot test, not a four-arm
speed comparison or full NVARC/ensemble validation. The wrapper verified
private/offline L4x4 metadata and no project code dataset. Saved version 1
finished `COMPLETE`; its downloaded
`work/opencode-l4-audit-20260922/short-canary-output/opencode_l4_short_canary_20260922/CANARY_RECEIPT.json`
reports `success`, four NVIDIA L4s, the cached-attention results above, and a
complete 32-token response to a 2,048-token prompt. No query labels or
competition submission were used. The notebook code cell started at 19:57:18
UTC, about 19 minutes 42 seconds after push, then ran for 720.3 seconds.
Offline asset setup reached its receipt at 142.6 seconds, and the TP4/MTP2
server reached readiness after another 522.5 seconds. The first 32-token
request took 44.2 seconds with 42.2 seconds to its first token; the server log
records first-request Triton JIT compilations, so this is a cold-start latency
sample rather than a steady-state decode benchmark. The server log records
12.6 GiB available KV cache per GPU, Marlin weight-only FP4 on L4, and no
preemption or OOM. The canary terminated its owned server. The provider-side delay reinforces why a
code-cell alarm alone is not an upload-to-completion bound.

Rebuild with `python3 scripts/create_opencode_l4_speed_benchmark_20260922.py`.
Summarize downloaded artifacts with
`python3 scripts/analyze_opencode_l4_speed_benchmark.py <output-directory>`.

## Representative request replay

A second serving diagnostic replays the first 16 initial requests from the
public September 19 run. Only request bodies were retrieved: every fixture has
exactly one system message, one user message, and eight tool schemas. No prior
assistant messages or tool responses are included. The first eight requests
form the c8 case; all sixteen form c16. Each case has a verified cache reset
and a repeated-prefix wave, with a 1,024-token generation cap and greedy seed
73. All four waves and all reset acknowledgements are required for a complete
arm. These are serving results, not solved-task results.

The serving-only replay no longer copies or probes unused OpenCode, PRoot, or
Bubblewrap executables. Its frozen notebook SHA-256 is
`0698cf0573a6fc8e78cecf5a823210e4c5517a375fc6c01764c0ce5e92d1d2e1`;
19 focused replay and analyzer regressions passed.

The TP4 control has one 8,192-token scheduler; TP2x2 has two independent
8,192-token schedulers. Both have an aggregate sixteen-sequence capacity.
Thus the replica comparison also changes aggregate prefill capacity. Both
arms use 90% GPU memory utilization; the separate quick-conclusion ensemble
currently has an explicit 8 GiB KV pool per GPU. The replay cannot establish
long-tail capacity equivalence for that production configuration.

The pinned vLLM wheel was inspected directly. Its automatic FlashInfer
selection probes NVIDIA's artifact server before rejecting unsupported GPU
architectures. The replay and readable candidates pass the supported
`--attention-config '{"use_trtllm_attention":false}'` in both arms to skip that
offline probe while retaining L4's existing attention path. The short canary
booted a TP4/MTP2 server on four L4s with this setting; the full replay and
quality impact remain unmeasured. The setting has not been promoted to the
packed production candidate.
[vLLM FlashInfer selection](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/utils/flashinfer.py),
[attention configuration](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/attention.py).

## Staged integration artifacts

The bounded validation notebook is
`notebooks/arc2026-nvarc-opencode-l4-audit-20260922.ipynb`, currently SHA-256
`204137597edec891688dd424e0f68a03eec8751aa3b24e015e2d66a92929a30d`.
It reserves a one-hour clock for the real four-worker NVARC primary, numerical
attention canary, PRoot probes, and OpenCode handoff. Its four-task panel and
forced holes preserve a byte-exact original primary and retained sibling rows.
The completed Kaggle version 6 used the previous SHA-256
`86189ad04758d6b216f5cf1301461dd95b430d1cfce2fef84294dc08e40bf120`;
the corrected local notebook has not been pushed.
Its private offline [Kaggle validation run](https://www.kaggle.com/code/jcole75/nvarc-opencode-l4-audit-20260922)
was pushed as version 1 at approximately 20:13 UTC. That run failed after
47.9 seconds of notebook execution: the Sorokin utility kernel mount took
precedence over Kaggle's compiled NumPy and PyTorch installations, causing
missing C-extension imports. The NVARC primary produced no valid submission;
the content/return-code gate correctly refused to run OpenCode. This is a
confirmed environment-path bug, not an ensemble score. A Kaggle CPU probe
reproduced the broken import order and proved the system packages work when
placed first. Five NVARC entrypoints now promote compiled site packages ahead
of the utility overlay, including in child-process `PYTHONPATH`; their runtime
hash gates were refreshed. A second Kaggle CPU probe of the patched
`starter.py` prefix passed both parent and child NumPy/PyTorch imports. The
repaired bounded artifact was pushed as version 2 at approximately 20:35 UTC,
with remote L4x4 selectors and the exact notebook SHA verified. Version 2 got
past the import failure, then failed after 121.9 seconds of notebook code:
its notebook process resolved the mounted evaluation challenges at
`/kaggle/input/arc-prize-2026-arc-agi-2`, but its NVARC child settings still
used `/kaggle/input/competitions/arc-prize-2026-arc-agi-2`. The child could
not open the challenge file; the primary content gate again correctly refused
the fallback. Kaggle's CPU execution used the *other* mount, so this mismatch
depends on the execution environment. The generated settings now resolve both
mounts in every process, for visible evaluation and hidden test challenge
inputs. A local synthetic test covers the alternate-path fallback. A private
[Kaggle CPU preflight](https://www.kaggle.com/code/jcole75/nvarc-challenge-path-cpu-preflight-20260922)
of the exact bounded settings passed in a fresh child process; its downloaded
receipt is
`work/opencode-l4-audit-20260922/challenge-path-cpu-output/NVARC_CHALLENGE_PATH_PREFLIGHT.json`.
Bounded version 3 was pushed with the same private/offline L4x4 selectors and
one-hour in-notebook clock. Its first execution cell started that clock at
20:58:15 UTC and recorded a hard stop at 21:58:15 UTC. All four NVARC workers
completed their fixed-panel tasks within 628 seconds. The primary process
receipt confirms a valid full-shape submission: 120 tasks, 172 test rows, 344
grids, two usable nonzero grids, and a byte-bound SHA-256. Its raw artifact and
the validation-only forced-hole baseline were preserved separately. The
handoff generated four panel-scoped fallback jobs and passed its strict plan
gate. Version 3 then failed at 647 seconds, before OpenCode model startup:
the runtime publication path called `_valid_grid` without defining it. The
error handler also called that validator, so it could not cleanly restore the
primary. Static undefined-name checking found a second missing helper,
`_read_bound_records`, in the same publication path. Both helper definitions
are now embedded in the generated runtime. Local execution of the exact
regenerated functions accepts the downloaded NVARC primary and a bound
synthetic records checkpoint; all unrelated undefined names in the bounded
runtime are globals established by earlier cells. Bounded version 4 finished
all four NVARC tasks and produced the same valid full-shape primary. Kaggle
marked the notebook process successful after 841.9 seconds, but its internal
`FINAL_RECEIPT.json` says `status:error`: the first PRoot probe could not import
`src.modules.opencode_arc_runner`. Earlier NVARC cells had already imported a
different `src` namespace from `/kaggle/working`, so prepending the unpacked
solver bundle to `sys.path` did not update the cached package search paths.
The source file was present in the bundle. The repaired runtime now activates
the bundle in both `sys.path` and cached `src`/`src.modules` namespace paths
before the probes. A private
[Kaggle CPU import preflight](https://www.kaggle.com/code/jcole75/nvarc-solver-import-cpu-preflight-20260922)
resolved the correct bundled module with that cache populated. A second
[Kaggle CPU transport preflight](https://www.kaggle.com/code/jcole75/nvarc-solver-transport-cpu-preflight-20260922)
ran the exact version-5 PRoot CPU and PRoot bridge probes to completion with
the version-5 bundle SHA; its receipt binds that version's notebook SHA and
records no GPU use. Version 5 ran private/offline on four L4s with the same
one-hour in-notebook clock. It completed the full NVARC primary, four PRoot
probes, TP4/MTP2 model startup, and an actual 27-token tool-call admission.
The runner then exited with code 1 before any ARC task generation because the
packed source omitted `scripts/arc_opencode_autonomous_contract.py`. Kaggle
again marked the notebook process successful, while its internal receipt says
`competition_phase_incomplete`. The saved runner log identifies the missing
module. A revised local verifier reproduces this exact import failure on the
version-5 bundle and passes with the promoted module included. A new
[Kaggle CPU transport/runner preflight](https://www.kaggle.com/code/jcole75/nvarc-solver-transport-cpu-preflight-20260922)
version 3 checks that module through the packed runner's real command-line
arguments, after the PRoot probes; its downloaded receipt binds the version-6
bounded notebook and bundle hashes. Version 6 completed on four L4s with all
four NVARC workers, a full-shape raw primary, four PRoot probes, TP4/MTP2
model readiness, and five OpenCode generation-evidence records covering all
four panel tasks. The runner exited zero and the notebook's terminal receipt
says `competition_predictions_banked` after 2,922.6 seconds of code execution.
This proves runtime admission and generation, not useful fallback output. All
five task/query records had the original `solver.py` stub after six
unchanged-code steps. No candidate passed training, `records_used=0`, and both
filled-slot counts were zero. The version-6 read-only analyzer therefore fails
its forced-slot-merge check, while its GPU, four-worker, PRoot, CUDA,
raw-primary, generation and notebook-exit checks pass. Its machine receipt is
`work/opencode-l4-audit-20260922/audit-report-v6.json`.
Across the four unique task groups, the model reported 148,366 output tokens
over the 1,505-second competition phase: about 98.6 generated tokens per
phase-second including sandbox and tool waits. This is effective end-to-end
traffic, not vLLM decode throughput or a matched speedup. Zero of those tokens
became an accepted grid in this run.
The terminal records expose a separate scheduling bug. With
`--no-task-timeout`, the worker gave its infinite primary stage the entire
finite shared scheduler window and clamped the configured no-write rescue to
zero. All four tasks accordingly report `no_write_rescue_ran=false`; for
example, `0934a4d8` consumed 97,433 input and 64,402 output tokens across six
unchanged-code steps without saving a solver. `_bounded_worker_args` now
reserves up to one quarter of each finite task/scheduler window for rescue,
while the L4 launch sets a finite 180-second, three-step rescue. Its existing
no-thinking, stop-after-first-nonstub policy is retained. The packed production
and bounded diagnostic notebooks and the source-inline ensemble were rebuilt
from this change. A one-task private
[L4 rescue canary](https://www.kaggle.com/code/jcole75/opencode-rescue-single-task-l4-canary-20260922)
uses the exact repaired bundle with a 30-minute code clock. It reuses the
byte-bound, label-free version-6 NVARC primary, preserves a real `981571dc`
attempt 2, and opens only attempt 1. Kaggle version 1 completed on four L4s;
the remote notebook's three code/description cells matched the local source
exactly after Kaggle normalized JSON formatting. Its code path took 1,205.3
seconds, well inside the 1,800-second clock: 137.0 seconds before server
launch, 566.0 seconds from server launch to readiness, then a 425.4-second
OpenCode phase. The primary solver stopped after six unchanged-code steps in
223.2 seconds. The no-write rescue **did execute** in the same session with
thinking disabled and a configured 180-second limit; it used two steps and
timed out after 200.3 seconds including termination overhead. It kept
exploring the training data and never edited `solver.py`. The runner exited
zero with one record, but `records_used=0`, `filled_attempt_1=0`, and
`training_ok_final=false`. The real NVARC attempt 2 remained byte-canonical
equal in the final submission; `retained_nvarc_slots=1` and
`retained_nvarc_preserved=true`. The read-only receipt is
`work/opencode-l4-audit-20260922/rescue-single-task-result-v1.json`.
This validates the budget and retention repairs on target hardware, not solver
quality, a public score, or an end-to-end run of the final readable notebook.
Versions 3-6 had an additional diagnostic-fixture bug:
the one-slot canary selected `0934a4d8` attempt 2, whose raw NVARC value was
the undecoded `[[0]]` placeholder. Its superficial grid validator accepted
that value, but the conservative slot classifier correctly marked it empty.
Thus those versions did not exercise retention of a real NVARC answer even
when they reached the merge. The corrected local fixture instead retains the
real 30-by-30 attempt-2 grid produced for `981571dc`, clears its attempt 1,
and uses `0934a4d8` as the two-hole task. Both the builder and read-only
analyzer now reject `[[0]]` as a retained canary. A local replay using the
byte-exact version-5 primary and a clearly synthetic OpenCode record preserved
that actual NVARC grid, checked one retained slot, and filled only its empty
attempt 1; its score-free receipt is
`work/opencode-l4-audit-20260922/corrected-fixture-local-replay.json`. This
proves merge behavior locally, not a corrected physical-L4 integration run.

The read-only analyzer now accepts four-worker completion from saved Kaggle
rank logs when `/kaggle/worker*` markers fall outside Kaggle's downloaded
working tree, but only alongside a successful, byte-bound NVARC primary receipt.
It classifies version 4 overall as pending because its OpenCode probes,
generation, and final slot merge are absent. It classifies version 5 as failed:
the bridge and server checks passed, but the OpenCode runner exited before
generating records.

The normal twelve-hour candidate is
`notebooks/arc2026-nvarc-opencode-l4-ensemble-20260922.ipynb`, SHA-256
`a0658c71ed9a24c66c5c7d7dfda1d7eff0130de4c084f30dfdf699138fdc04b7`.
It retains normal hidden-rerun gates and contains no forced-hole fixture. Both
artifacts use bundle SHA-256
`007ba20bb3112efc1498fa32dcc9ee4cf1a5089de6eeb424db88286873ee724d`.
Staging and CPU verification are not claims of completed GPU validation.
The primary's normal upper clock is also twelve hours, while the ensemble
requires 70 minutes left before starting OpenCode. Thus the current policy
does not guarantee residual OpenCode time if a full hidden NVARC run consumes
its allowance. No evidence from this short panel establishes the right
quality tradeoff for shortening the primary; this needs a matched hidden-rerun
or fixed-panel comparison before changing the normal competition budget.

## Readable notebook candidates

The final-source candidates keep the binary runtime, NVFP4 weights, and offline
vLLM wheel inputs. They no longer hide the project Python source in a compressed
archive. The code is presented as individual `%%writefile` cells, followed by
an exact checksum manifest and a launch cell that checks every source file
before model startup. Settings and their purpose appear at the top. The
ensemble keeps the existing NVARC primary settings and seven runtime hash gates.

* [OpenCode notebook](../../notebooks/arc2026-opencode-l4-readable-20260922.ipynb):
  21 source files plus the visible-only scorer in its own readable, in-memory
  cell, SHA-256
  `2c2ec4b38f85a4b6d1cf78c6da46af6880f9004865160cfc65ee4bcb3595dd0e`.
* [NVARC + OpenCode notebook](../../notebooks/arc2026-nvarc-opencode-l4-readable-20260922.ipynb):
  19 shared source files, the original NVARC cells and all seven hash gates,
  SHA-256
  `4b707bf2c7a727f918f947e97b217f9c67efb1fcfb0715ed724a70822aa27409`.

The source set omits ancillary smoke and comparison scripts that the production
runner does not call. It retains the exact bytes of each admitted Python module
except the standalone runner's `_bounded_worker_args`, whose shared-deadline
split now matches the repaired ensemble policy. A late standalone task with
roughly 3,000 seconds left and a 4,200-second primary stage now reserves its
configured 600-second no-write rescue inside that window; previously it lost
the rescue entirely. The source manifest binds the transplanted function and
a focused regression executes it from the final notebook cell.
The original OpenCode-only notebook already carried its custom source, but hid
it in a compressed archive and escaped scorer string. The readable version
keeps the binary/model/wheel inputs and exposes the custom code as Python cells.
Its Kaggle runner command is now explicit in the launch cell; the frozen
`COMMANDS.json` from a prior GH200 run, whose old absolute paths were rewritten
at runtime, is no longer an attached source file. A regression compared the
complete old and new argument vectors byte for byte after Kaggle path and
settings substitution, except for the intended endpoint change. The final
notebook also removes the audit-only HTTP capture proxy and its module,
routing OpenCode directly to the local vLLM server. The original capture
script remains in the audit source and tests. Direct-server admission and
PRoot bridge transport passed separate physical-L4 and CPU checks in the
ensemble path, respectively; no relative throughput gain is claimed for this
cleanup.
The visible public scorer remains an in-memory source string for its isolated
`python -I -c` process. It is never written into the solver-controlled bundle;
the exact original scorer bytes and CLI contract were verified locally.
The local verifier reconstructed the notebook file cells and invoked each
notebook's real runner command against the embedded parser; both accepted the
PRoot bridge argument without starting a model. Four independent source,
checksum, clock-order, and tamper-rejection regressions passed. A private Kaggle
CPU preflight of the actual OpenCode source cells
([saved version 2](https://www.kaggle.com/code/jcole75/opencode-readable-inline-cpu-preflight-20260922))
completed: 23/23 inline source hashes matched, 22/22 Python modules compiled,
and the isolated visible scorer CLI ran. Its downloaded receipt is
`work/opencode-l4-audit-20260922/cpu-preflight-output-v2/READABLE_PREFLIGHT.json`,
which binds the prior readable source notebook SHA-256. A fresh CPU-only
preflight [version 3](https://www.kaggle.com/code/jcole75/opencode-readable-inline-cpu-preflight-20260922)
for the explicit-command source completed: 22/22 source hashes matched,
22/22 Python modules compiled, and the isolated visible scorer CLI ran. Its
downloaded `work/opencode-l4-audit-20260922/cpu-preflight-output-v3/READABLE_PREFLIGHT.json`
binds that intermediate SHA-256. Version 4 of the same private CPU
preflight completed after capture removal: 21/21 source hashes matched,
21/21 Python modules compiled, and the isolated scorer CLI ran. Its
`work/opencode-l4-audit-20260922/cpu-preflight-output-v4/READABLE_PREFLIGHT.json`
binds the pre-description-update notebook SHA-256 and records no GPU use.
Version 5 repeated the same source/scorer check after clarifying the top
description. Version 6 checks the final notebook SHA above after the late-task
rescue-budget repair; its receipt is
`work/opencode-l4-audit-20260922/cpu-preflight-output-v6/READABLE_PREFLIGHT.json`.
The separate
[ensemble CPU preflight](https://www.kaggle.com/code/jcole75/ensemble-readable-inline-cpu-preflight-20260922)
completed on the original readable candidate: seven NVARC files and all 18
shared modules matched their Kaggle-written hashes and compiled. Its downloaded receipt at
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v2/ENSEMBLE_READABLE_PREFLIGHT.json`
binds the original ensemble notebook SHA-256. Version 3 of the same private
CPU preflight also completed after the Sorokin path repair: its downloaded
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v3/ENSEMBLE_READABLE_PREFLIGHT.json`
binds the prior readable ensemble SHA-256 and verifies the seven NVARC and
18 shared files. The subsequent challenge-mount repair changed `settings.py`
again. Version 4 of the same CPU preflight also completed, and its
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v4/ENSEMBLE_READABLE_PREFLIGHT.json`
receipt binds the prior readable notebook SHA-256 and verifies all seven
NVARC and 18 shared source cells. Version 5 also completed after the
publication-helper repair. Its downloaded
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v5/ENSEMBLE_READABLE_PREFLIGHT.json`
receipt binds the then-current readable notebook SHA-256 and verifies the same
seven NVARC and 18 shared source cells. Version 6 completed after the cached
package-path repair; its downloaded
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v6/ENSEMBLE_READABLE_PREFLIGHT.json`
binds the prior SHA and verifies all seven NVARC and 18 shared cells. Version 8
completed after the autonomous contract source was added; its downloaded
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v8/ENSEMBLE_READABLE_PREFLIGHT.json`
binds the prior readable SHA and verifies all seven NVARC and 19 shared source
cells. Version 9 completed after the rescue-budget repair; its downloaded
`work/opencode-l4-audit-20260922/ensemble-cpu-preflight-output-v9/ENSEMBLE_READABLE_PREFLIGHT.json`
binds the rescue-budget source SHA, verifies all seven NVARC and 19 shared
source cells, and records no GPU use. The final introductory description was
clarified for the separate visible and hidden paths. CPU preflight version 10
binds the current readable ensemble SHA above; the matching OpenCode-only CPU
preflight is version 5. Version 7's CPU preflight omitted the empty `src/__init__.py`
creation cell because it selected fixed cell positions; version 8 selects
the actual source cells and initializer against the checksum manifest.
IPython appends a final newline
to the seven NVARC `%%writefile` bodies; the existing notebook hash gate
already accepted those hashes. The first CPU preflight erroneously expected
the literal cell bodies without that newline; its corrected second version
passed, and the local verifier now checks actual Kaggle-written bytes.
This verifies Kaggle's notebook cell/writefile mechanics, not model startup or
L4 performance. Physical L4 execution of the readable candidates remains
pending. The push wrapper now accepts Kaggle's observed CPU-only
`machine_shape: "None"` serialization without relaxing its GPU-shape check.
Private/offline L4x4 launch scripts for the exact readable notebook SHAs are
`work/opencode-l4-audit-20260922/launch_readable_opencode.sh` and
`work/opencode-l4-audit-20260922/launch_readable_ensemble.sh`; neither has
been launched. The prior long diagnostic was canceled; the short L4 canary
completed and no longer occupies its GPU slot.

## Validation so far

The final combined runner, capture, fixed-budget, ensemble, fallback,
baseline-binding, evaluator, overlay, publisher, standalone-bundle and synthetic
serving suite passed **256 tests**, with one explicit root-only staged-PRoot
opt-in skip, in 40.25 seconds. The log is
`work/opencode-l4-audit-20260922/final-runtime-tests.log`.
After the rescue-budget repair, the fallback, merger, and slot-binding suite
passed 65 tests; the focused overlay and notebook-builder suite passed its
corrected expectations, the readable notebook suite passed 6 tests, and the
readable/analyzer/repair suite passed 37 tests. The bounded and production
packed-command verifiers and both source-inline verifiers also passed against
their current notebook SHA-256 values. The completed single-task canary is the
targeted physical-L4 test of rescue behavior; the tests remain CPU checks.
The notebook builders and representative replay are checked separately. After
the challenge-mount, publication, package-path, and missing-contract repairs,
focused builder/analyzer tests passed; the regenerated handoff validator accepted the
actual downloaded primary and a synthetic checkpoint with matching records.
The corrected retained-slot fixture and analyzer then passed their 12 focused
regressions, including a negative test that rejects a `[[0]]` raw candidate.
Both production and bounded bundle verifiers and the readable-source verifier
accepted their exact regenerated notebook hashes and launch contracts. The
packed verifier now invokes the selected autonomous-contract identity, catching
the exact version-5 failure before GPU launch; the readable verifier does the
same. Static undefined-name checking of the production launch cell passed.
The short L4 canary proves attention fallback numerics and basic server/request
execution on the target GPUs. It does not validate the full readable notebook,
NVARC primary, ensemble handoff, solver quality, or a relative speedup. Those
conclusions require separate terminal receipts.
The benchmark source compiles, refuses hidden competition reruns, carries no
query labels or solver bundle, and records physical GPU identity at startup.
The test checks that incomplete waves cannot receive a speed ratio and that
metrics from multiple replicas aggregate correctly.

No competition submission or hidden-rerun score has been created by this audit.
