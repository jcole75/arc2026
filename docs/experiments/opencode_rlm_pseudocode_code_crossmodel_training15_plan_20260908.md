# Cross-model RLM pseudocode-to-code comparison plan

**Status (2026-09-08 10:24 UTC):** frozen and queued on GH200 as `opencode_rlm_pseudocode_crossmodel_training15_20260908`, PID `3806308`, verified live and waiting for the summary comparison. No crossmodel model generation has started. The current full120 reference is preserved. See the dispatch record below; earlier implementation notes describe prior checkpoints.

This plan compares a single label-safe Qwen3.8-27B RLM teacher pass that writes pseudocode with two matched native OpenCode coder arms: Qwen3.8-27B and Qwen3.5-9B. Both coders receive the exact same frozen pseudocode handoff, ARC panel, training examples, query inputs, seed policy, verifier, and uncapped root policy. The comparison is about the deployed systems: the 27B arm is NVFP4 and the 9B arm is BF16 Qwen3.5.

## Frozen panel

Reuse the canonical training15 panel at `eval_out/opencode_rlm_training15_20260907/bundle/challenges.json`. Its SHA-256 is `8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0` and its task IDs are:

`332efdb3, d4c90558, 18286ef8, 4258a5f9, 712bf12e, b0f4d537, 42f14c03, 2697da3f, a04b2602, 22168020, 39e1d7f9, 5ad4f10b, 1a07d186, ae3edfdc, 42a15761`

The model bundle may include training pairs and query inputs, but it must not include `data/arc-agi-2_training_solutions.json`. That file is loaded only by the host-side scorer after an arm freezes. The teacher, helper, coder, worker, and scheduler receive no query labels or query predictions.

## Protocol

1. Run one 27B RLM teacher pass. The teacher can inspect training examples through the existing depth-one REPL/helper policy, but its frozen per-task output is pseudocode only. It cannot write `solver.py`, emit executable source, render query outputs, or see query labels. Freeze the teacher journals and an `opencode-rlm-pseudocode-handoff-v1` artifact before any coder request.
2. Run two coder arms separately: `rlm27b_pseudocode_to_27b_code` and `rlm27b_pseudocode_to_9b_code`. They consume byte-identical handoff and panel files. Their code phase uses the same native OpenCode prompt, sandbox, supplied-training verifier, stop-on-training-pass behavior, and no repair/direct-grid fallback.
3. Use one primary candidate per task and arm in this first comparison. A duplicate top2 slot can be added later only as a separately declared matched follow-up. Do not compose a 27B candidate with a 9B candidate in the primary result. Compute official-equivalent top1/top2 for each arm only after the host freezes the arm; incremental task checkpoints may be scored for the dashboard but never feed back into any model or scheduler.

The root policy stays the proven uncapped policy: context 65,536, output 32,768, `--no-task-timeout`, zero deadline flags, no arbitrary per-task ceiling, RLM helper limit of two calls at 8,192 tokens and 90 seconds, and no query inputs in helpers or REPL. Natural completion, credit failure, transport failure, and tool failure must remain separate from model failure.

The handoff/binding hashes identify the intended panel and handoff bytes. The native CPU smoke now proves actual common-handoff consumption and separate teacher/helper/coder routing with scripted responses. It does not prove actual Qwen runtime admission, throughput, or accuracy.

## Audit of existing support

- `eval_out/opencode_rlm_training15_20260907/bundle/scripts/eval_opencode_precommit_reconcile_arc2.py` has one `base_url/model_id` and a code-writing prompt; it cannot route teacher and coder models independently.
- `eval_out/opencode_rlm_training15_20260907/bundle/scripts/arc_rlm_support.py` provides the useful loopback-only helper, host call counter, journal, and query-input exclusion. The new runner should preserve those semantics while routing only the teacher/helper to the 27B endpoint.
- `scripts/opencode_text_handoff.py` exposes verified `rule/evidence` from a code teacher. `scripts/prepare_opencode_reasoning_code_handoff.py` exposes prior code/reasoning. Neither is a pseudocode-only live handoff.
- `scripts/run_opencode_reasoning_code_handoff.py` is single-model and assumes a `repair_think4k` source.
- `scripts/run_arc_visual_pseudocode_pair.py` proves a historical direct pseudocode→code shape, but it is same-model, direct inference rather than the current RLM protocol.
- `scripts/build_qwen_pseudocode_code_distill_corpus.py` is an SFT corpus builder that includes source code and host re-execution; it must not be used as the live handoff.
- `eval_out/opencode_qwen35_9b_comparison_20260906/run_arm.sh` is useful precedent for two endpoint routing, but its fixed timeout and repair semantics are not comparable.
- `scripts/opencode_early_answer_consumer.py` and `scripts/opencode_early_answer_worker.py` provide the host checkpoint/verifier boundary to adapt.

## Required implementation

Create new files rather than editing active/frozen bundles:

- `scripts/run_opencode_rlm_pseudocode_code_crossmodel.py`: explicit teacher and coder endpoints, teacher freeze boundary, two coder-arm execution, durable clocks/records, and host-only scoring hooks.
- `scripts/opencode_rlm_pseudocode_handoff.py`: builder/loader for `opencode-rlm-pseudocode-handoff-v1`; reject code/source, query output, labels, panel drift, and task digest drift.
- `tests/test_opencode_rlm_pseudocode_code_crossmodel.py`: fake dual loopback endpoints plus training-only verifier smoke. It must prove root/helper calls stay on 27B, coder calls reach the selected 27B or 9B endpoint, both arms use the same handoff bytes, and no score/label data reaches any model request.

Before GPU use, each endpoint needs a label-free `/models`/decode admission smoke, native OpenCode tool/parser smoke, streaming capture check, and worker/host verifier check. Record cold startup separately from warm generation.

## Next action

### Coder adapter and native routing smoke implemented

The existing single-code runner now accepts `--pseudocode-handoff`. It validates
the exact frozen panel and handoff once before scheduling, retains only the
per-task pseudocode entries in memory, and injects the matching text into the
actual `evaluate_code_only_task` solver prompt. It rejects changed tasks and
mixed initial-source/AIRV configurations, records handoff and per-task hashes,
and binds the handoff hash into checkpoint-resume identity. The model receives
the pseudocode text, not teacher provenance records or source fields.

The CPU adapter tests exercise the actual seeded training-only verifier on a
controlled program, compare identical coder prompts under separate model and
endpoint configurations, reject task drift before workspace creation, and prove
that a later edit to the input file cannot replace already-bound text. They
instrument `run_stage`; they do not prove native HTTP routing or GPU behavior.
The handoff/adapter/REPL/helper/integration/fallback suite passes 120 tests, with
an additional targeted resume-binding check after that run.

The native RLM teacher adapter and full scripted-endpoint smoke now pass; see
`opencode_rlm_pseudocode_native_smoke_20260908.md`. A synthetic teacher handoff
was generated through real OpenCode REPL/helper/tool calls and consumed by
both real native coder processes. No actual Qwen teacher handoff or GPU
comparison has run. The panel controller and frozen dispatch bundle are now complete. Actual model admission is deferred until the queued experiment owns an available GH200.

## Shared teacher timing

`scripts/account_rlm_crossmodel_timing.py` charges the full common teacher to each reconstructed candidate, retains server startup, predispatch delay, and generation separately, and reports the actual experiment span including gaps. A reused server has unknown cold startup cost. Interrupted phases and missing or inconsistent clocks cannot become completed timing comparisons. These reconstructed totals are exploratory; a winning pipeline still needs an independently measured, matched held-out end-to-end run to establish the half-time target.

## Concurrent teacher panel implementation

`scripts/run_opencode_rlm_pseudocode_teacher_panel.py` now runs the fixed panel at configurable concurrency (default 15), atomically saves each task as it finishes, and freezes the common handoff only after complete natural, protocol-clean teacher coverage. Failed or partial tasks remain visible and cannot become a silently reduced successful panel. `records.json` is frozen and hash-bound before publication; final panel clocks include handoff freeze overhead. Root usage retains its completed-step accounting flags; helper usage remains separate in the preserved journals.

A two-task native CPU smoke passed at `eval_out/opencode_rlm_pseudocode_native_smoke_20260908/panel-native-v1/RECEIPT.json`: both real OpenCode tasks overlapped, both helper responses arrived, all ten HTTP requests were saved, and one two-task handoff was validated. This is synthetic plumbing evidence, not a model inference or score result. Actual server admission and coder generation remain pending behind the existing reference, vision, and summary experiments.

## Verified GH200 dispatch

The three-stage queue was dispatched at 2026-09-08 10:19:05 UTC and independently rechecked with `ps` at 10:24 UTC. It waits for the summary comparison to finish successfully and for an empty GPU, then runs `teacher27 → coder27 → coder9`. All stages use the fixed public-training15 panel and c15. This is a development comparison, not evidence that the public-evaluation goal is met.

The exact frozen bundle is `eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908/bundle/`. All 33 manifest entries and both pinned source-model configurations passed remote validation without lifecycle actions. Manifest SHA256: `ec71713ea519282a22cad2f3268171203b04e8bde9ed78d9ed55096fb2aa022f`; PLAN SHA256: `4dde425af36e8217f13125f9f173c67f37e63d2ecdcee5cd39191c115f580ee0`.

The implemented orchestration is `run_rlm_pseudocode_crossmodel_queue.py`, with separate teacher-panel and coder-arm launchers. It supersedes the earlier proposed monolithic filename. Each stage starts a fresh owned model container. Teacher27 and coder27 use Qwen3.8-27B NVFP4 with MTP2 and 262,144 server admission; coder9 uses Qwen3.5-9B with MTP1 and 131,072 admission. All use a 40 GiB KV allocation, max-seqs 15, and the same 65,536/32,768 OpenCode context/output policy. A label-free long-request admission canary runs before generation. The deployed model families and precisions differ, so this compares practical systems rather than isolating parameter count.

Real OpenCode native-tool smoke tests passed both locally (1.18.21) and on GH200 (1.18.23), using scripted model responses and no GPU inference. The GH proof exercised two concurrent teachers and both coder arms, with 26 captured HTTP requests and one shared handoff. These prove plumbing and runtime compatibility, not Qwen accuracy or throughput. Evidence is retained in `REMOTE_NATIVE_VALIDATION.json` and the 8T `native_validation/` archive.

The immutable dispatch receipt is `eval_out/opencode_rlm_pseudocode_crossmodel_training15_20260908/DISPATCH_RECEIPT.json`; source identity, model assets, native validations and remote manifest validation have separate receipts in that directory. Earlier freeze and draft receipts remain historical records.

Startup, admission, generation, handoff freeze and completion clocks are saved separately. The observed experiment span includes the other control arm; it is not a standalone pipeline runtime. The timing accountant charges the complete teacher cost to each reconstructed candidate. A winner still requires an independent matched end-to-end held-out public-evaluation run and actual L4 validation.
