# Two-hour four-L4 executable RLM diagnostic

The user authorized up to two hours for this diagnostic, overriding the earlier 30-minute public-run limit for this test. Version 1 completed at the provider but failed the notebook isolation check before loading the model. It is a visible diagnostic, not a scored competition submission.

Actual notebook: https://www.kaggle.com/code/jcole75/opencode-rlm-l4x4-budgeted-diagnostic

Kaggle normalized the requested new slug from the title. Root verified the returned slug, pulled its source, and checked source-cell equality against the local export, private/offline settings, all three dataset attachments, the pinned Docker image, and NvidiaL4/nvidiaL4 metadata. No duplicate push was made. The downloaded GPU_ALLOCATION receipt confirms four NVIDIA L4 devices (23,034 MiB each, driver 580.159.04). The FINAL_RECEIPT reports Landlock ABI 0 versus required ABI 4, status error, and 0.235 seconds of notebook runtime. No model or ARC task ran.

## Version 1 protocol

- One 7,200-second ceiling including setup and model startup, requested through Kaggle and enforced in the notebook; maximum nominal charge is eight GPU-hours. Prelaunch unreserved quota was 33.68 GPU-hours.
- Ordinary executable RLM, Qwen3.8-27B NVFP4, digits, root context 65,536 and output allowance 32,768; no tiny reasoning ceiling or internal per-task timeout.
- Prepared L4 TP4 profile: vLLM 0.27.1, MTP2, 262,144 server context, eight GiB KV per GPU, maximum 15 sequences and 8,192 batched tokens, Qwen coder tool parser.
- First phase: training tasks 332efdb3, d4c90558, 18286ef8 at concurrency 3. Setup, startup, and this canary share a 30-minute phase deadline.
- A naturally completed canary with executable source, complete query-index records, and clean protocol audits permits the fixed public-eval random15 phase at concurrency 15 on the same hot server. Query accuracy is never a gate. Remaining time includes a three-minute cleanup reserve.
- Public panel hash: `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`. This is the existing exposed research panel, including six known collection/training overlaps; it is not independent confirmation.
- Embedded challenges contain training outputs and query inputs only. The attached ARC competition data are outside the solver's Landlock access. No solution file is read or score computed by this notebook; later scoring is host-side.
- Predictions, task records, code, prompts, raw outputs, and timing receipts are retained. Budget censoring and infrastructure failure are distinct phase outcomes. Installed wheels/site packages use disposable temporary storage rather than Kaggle output storage.

## Validation and evidence

Root checks exercised the generated notebook's actual embedded-bundle verification, label-free panels, Landlock path/network denial, unchanged generous reasoning arguments, cancellation of a real owned subprocess, complete query-index gate, and acceptance/rejection of parsed model-admission responses. These CPU checks passed; they are not an L4 performance result.

The model configuration hash and weight file sizes match the current GH200 model. Full weight-content equality has not been independently rehashed. The wheel manifest is content-pinned and wheel packs are verified at runtime. Four actual L4 devices, Landlock ABI 4, model health, and a parsed readiness tool call are required before ARC inference.

Evidence directory: `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_preflight`. It includes ROOT_KAGGLE_DISPATCH.json, ROOT_GENERATED_NOTEBOOK_VALIDATION.json, the pulled remote notebook and metadata, and asset/preflight receipts. The pulled notebook and exported notebook may differ in metadata serialization; source cells were compared exactly.

No official score or throughput result is claimed yet. Preserve elapsed setup/canary/public costs separately and together; compare host-scored predictions only after downloading the actual run outputs.

## PRoot compatibility repair (version 2 completed with startup error)

The replacement explicitly selects the existing hardened PRoot runtime and adds an opt-in RLM relay bridge. This changes the isolation transport, not the model, task panels, reasoning allowance, or scoring policy. PRoot uses the outer offline network and cannot enforce per-port TCP isolation; this is recorded as a compatibility difference from Landlock and the GH200 isolated runs. The Kaggle notebook remains private and offline, with query answers outside the minimal solver root.

Before loading vLLM, the notebook checks real unprivileged execution, denied access to a host canary and foreign process file descriptors/root, and denied writes to the trusted Python runtime. It then uses a fake model endpoint to exercise actual OpenCode shell reads and native writes. Local root-to-nobody checks pass. Native reads reproduced the known PRoot file-not-found bug, so that tool remains disabled under the existing compatibility policy; no native-tools-verified claim is made.

Version 1 outputs are preserved under `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_live`. Version 2 preparation and CPU receipts are under `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v2_prepared`. The fixed 15-task score denominator remains mandatory, even if the runtime budget leaves tasks unanswered.

Version 2 was pushed and Kaggle reported RUNNING. The returned source cells match the export byte-for-byte after normalizing notebook source string/list serialization. Private/offline settings, pinned image, three datasets, and NvidiaL4/nvidiaL4 selectors were verified. This version has a 7,140-second (119-minute) total ceiling, leaving margin for the brief version 1 failure within the user-authorized test budget. Runtime/model readiness and ARC scores are not yet observed.

The root's model-free end-to-end fallback test used a synthetic task, the actual OpenCode and hardened PRoot binaries, real unprivileged execution, and a fake provider. It banked the expected prediction with training verification and a clean protocol audit in 8.7 seconds. The generated notebook passed manifest, input-only panel, argument, cancellation, complete-index gate, and tool-admission checks. Twenty focused existing relay/tool-policy tests passed; the delegate additionally reported 3 bridge tests and 109 existing harness tests passing (one skipped). These checks establish readiness to test, not ARC accuracy or L4 throughput.

## Version 3: vLLM CLI correction

Actual version 2 Kaggle receipts confirm that all sandbox and OpenCode tool probes passed on four L4s, and offline wheel installation completed. vLLM then exited before model loading because v0.27.1 rejects `--disable-log-requests`. Its own emitted help lists `--no-enable-log-requests`; all other switches in the corrected command also appear in that runtime help. Version 2 used 237.21 seconds including setup/cleanup and ran no ARC tasks.

Version 3 replaces that one switch, preserves the exact validated v2 solver bundle, and uses a 6,900-second (115-minute) total ceiling to leave room for the earlier diagnostic overhead. It was pushed successfully and the provider reported RUNNING. The published source, private/offline settings, pinned image and NvidiaL4/nvidiaL4 selectors were verified. Model readiness and ARC scores remain unavailable. Version 3 receipts live under `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v3_prepared`; version 2 outputs are retained separately under the corresponding `proot_v2_live` and `proot_v2_logs` directories.

## Version 3 result and version 4 repair

Version 3 is terminal. Its actual notebook elapsed time was **786.8356 seconds (13.11 minutes)**; the provider/browser elapsed clock included a much longer interval before notebook execution. Do not use that displayed clock as GPU inference time. No ARC phase ran and there is no score or completed-inference throughput measurement.

The model and MTP weights loaded on four L4s. Rank 0 reported 5.47 GiB model-loading memory and 104.89 seconds for model loading, followed by 111 seconds of torch compilation. Startup then failed while building FlashInfer's sampling extension: `/usr/bin/ld: cannot find -lcuda`. This is a missing linker-visible CUDA driver name, not a demonstrated model OOM. Preserve the rank-specific nature of the memory observation; it is not total serving memory or a concurrency capacity measurement.

Version 4 restores the installed-driver `libcuda.so` symlink and `LIBRARY_PATH`/`LD_LIBRARY_PATH` setup already present in our other Kaggle generators. A C++ compile/link/driver-call preflight runs before model startup; the exact generated helper passed locally. It retains the same solver bundle, model, task panels, and inference settings. It also prints bounded server-log and GPU-status observations every 30 seconds. Two focused generated-code tests passed. These local checks do not establish the Kaggle fix until that runtime passes them.

The new diagnostic has a **6,000-second (100-minute) cap**; versions 1–3 used approximately 1,024.3 notebook seconds in total. Version 4 was pushed to the same private notebook, and Kaggle reports RUNNING. Root pulled and verified the exact source cells, pinned image, NvidiaL4/nvidiaL4 settings, offline mode, three datasets, and no competition attachment. Earlier pushed metadata did attach the competition despite the diagnostic wrapper's intent; the minimal solver root still kept those host files inaccessible. Version 4 removes that attachment explicitly through the exporter.

Version 4 preparation, local CUDA preflight, remote source verification, and dispatch receipts: `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v4_prepared`. Model readiness, ARC results, and L4 throughput remain pending.

## Version 4 terminal observation, 2026-09-09 20:57 UTC

Kaggle reports COMPLETE, but the diagnostic failed immediately: the actual runtime exposed one Tesla P100-PCIE-16GB rather than four L4s. The explicit hardware guard stopped before installing packages or loading the model (diagnostic elapsed 0.0803 seconds; notebook overhead separate). Both saved dispatch selectors were NvidiaL4/nvidiaL4. Consequently the CUDA linker repair has not yet been exercised on Kaggle, no ARC phase ran, and no L4 throughput or score result is available. Provider-status receipt now reflects this failure. Accelerator assignment needs diagnosis before another push; do not treat the provider COMPLETE state as successful execution.

## Version 5: restore the required competition attachment

The official [ARC competition accelerator instructions](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/overview/upgraded-accelerators) restrict L4s to notebooks attached to the competition. Removing that attachment in version 4 was a packaging mistake. Version 5 restores `arc-prize-2026-arc-agi-2` explicitly. The host mount remains outside the minimal PRoot guest; the pre-model child-operation probe must deny `/kaggle/input`, foreign-process roots and file descriptors. No solution file is read by the notebook or solver. This remains a private visible diagnostic, not a scored submission.

Version 5 was pushed with an explicit `NvidiaL4` accelerator and 6,000-second timeout. The exact remote source cells, competition attachment, private/offline state, pinned image, three datasets and both accelerator selectors were verified. The active-job UI reports version 5 running with GPU L4 x4; actual child hardware and model admission are pending. The solver bundle hash is unchanged; generated source differs from v4 only in run ID and provenance metadata. Remaining unreserved quota before launch was 33.076 GPU-hours. Evidence: `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_prepared`.

Live version-5 logs subsequently confirmed four GPU rows of 23,034 MiB each and advancement past the CUDA linker preflight into server startup at 194.3 seconds. At 224.36 seconds, server PID 252 was still live. This verifies the driver-link preflight on Kaggle; FlashInfer JIT, full model admission and ARC inference remain pending.

## Version 5 live inference, 2026-09-09 21:17 UTC

Startup passed the previous CUDA linker failure: SERVER_READY at 770.4 seconds and parsed MODEL_ADMISSION at 814.0 seconds. The three-task training canary then started at concurrency 3. At runtime 874.17 seconds the solver process was live, all four L4s were 87–94% utilized, and serving memory was 16,597–16,703 MiB per GPU. Recent aggregate generation rates were 38.5–66.2 tokens/second; these are short server intervals, not completed-task throughput. No task completion, query score, or public-eval launch was yet observed. Live evidence is in LIVE_TRAINING_20260909T2117.json under the v5 preparation directory.

The later warm decode intervals at 21:20:32–21:21:02 UTC reached 95.4–106.7 aggregate tokens/second across two active requests with zero prompt traffic, 87–89% GPU utilization, 8.1% KV occupancy, and 70.5–85.4% MTP acceptance. This corrects the interpretation of the initial lower throughput: request startup/tool churn affected those intervals. At runtime 1,174.85 seconds the canary process remained live; no terminal canary or public-launch receipt was visible. Do not infer completed tasks from the active request count.

Decision: retain the frozen run through its canary/public gates. If c15 throughput is poor, the next serving experiment should isolate max_num_batched_tokens (8,192 versus 32,768), using matched prompt/context/output lengths and charging startup. This is a conditional experiment, not queued or running, and current low-concurrency measurements do not establish c15 throughput or prove that a larger batch will help.

## Public evaluation running, 21:26 UTC

The three-task training canary passed its frozen protocol gate and public random15 launched at 1,391.4 startup-inclusive seconds (23.19 minutes). At 1,451.50 seconds public runner PID3728 was live with 15 active requests, zero waiting, 100% utilization on all four L4s and 17,183–17,209 MiB allocated per GPU. About 72.8 minutes of public-phase budget remained before cleanup. The first c15 intervals are prefill-heavy; neither sustainable throughput nor public score is established. Evidence: LIVE_PUBLIC_START_20260909T2126.json in the v5 preparation directory.


## Version 5 terminal result, 22:41 UTC

The actual four-L4 test retained **6/23 test outputs (26.09%) top-1 and top-2** under Kaggle's output-weighted rule, scored host-side from the final saved submission. The older **5.5/15 (36.67%)** is a task-macro diagnostic and overstates the Kaggle-equivalent rate on this panel. Five tasks were fully solved, and one two-query task received half task-macro credit. Six tasks have complete solver records; nine were budget-censored. All 23 test outputs remain in the score denominator. The submission schema contains placeholder rows for all tasks, which is not evidence that all tasks completed.

Total startup-inclusive time was **5,871.35 seconds (97.86 minutes)**, including setup, model admission, the three-task execution check, public solving and archive creation. This is **3.68 correct test outputs/hour**; the older 3.37 number was task-macro points/hour. The public phase itself ran about 73.97 minutes, then its documented global budget stopped the remaining process group. The provider reported COMPLETE; the experiment outcome is `public_phase_budget_censored`, with no reported infrastructure error. This is a locally scored public-evaluation diagnostic, not a Kaggle leaderboard score or an untouched confirmation panel.

This establishes usable executable output on actual four-L4 hardware after the prior runtime failures. It does not establish the score-and-speed goal or incremental gain over NVARC: no matched NVARC residual score has been computed for this diagnostic. Recent tail intervals sustained roughly 260–290 aggregate generation tokens/second with nine active requests and no waiting. Cold model admission consumed 13.57 minutes, and the training execution check another 9.62 minutes; those costs remain charged.

The downloaded 117,987,099-byte archive matches the final receipt SHA-256 `d4cf7a2690df2498416ab4fc03a94bddc9228a241be81f73d3da7b6349962ec8`. Evidence root: `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/`. `HOST_SCORE.json` records full-panel scoring, per-query correctness, input hashes and the total clock. The nested run directory contains `FINAL_RECEIPT.json`, `RECEIPT_PREARCHIVE.json` and `diagnostic_artifacts.tar.gz`. Raw trajectories are preserved for execution analysis; query solutions were used only by the separate host scorer.
