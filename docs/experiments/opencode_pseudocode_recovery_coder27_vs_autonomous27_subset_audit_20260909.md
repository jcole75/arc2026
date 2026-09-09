# Coder27 recovery versus autonomous27: current fixed training-trace subset audit

Generated UTC: `2026-09-09T08:11:57.863597+00:00`. The archive hashes and task selection below are an as-of receipt; the coder archive was still receiving checkpoints during the broader run.

This is a label-safe trace audit. It reads only the two retained `records.json` archives, prompt/training-stage metadata, reasoning/content lengths, tool-event metadata, and nested stage usage. It does not read query labels, host scores, or use correctness to select tasks.

## Fixed scope and receipts

The current intersection of completed task IDs, sorted lexicographically, begins with `16b78196`, `4c7dc4dd`, `58490d8a`. Those three IDs are the fixed sample. `4c7dc4dd` has two query rows in each archive but one shared solver stage; it is deduplicated once for every total below.

- Recovery coder27: `/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/coder27/output/records.json`; SHA-256 `576a6136cf578476ce071d6595be10e7131236f47380fc1cf8f326929e1b5706`; 9 unique task IDs in 11 rows at this read, against a planned 14 tasks.
- Autonomous27: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/text/pilot/records.json`; SHA-256 `5971bb738965f80eb5fe5ef9d4c6b16a492c60c25e367389990e13810ebc9570`; 15 unique task IDs in 23 rows, against a planned 15 tasks.
- Both use context 65,536, output limit 32,768, top-level `stage_timeout=null` with `no_task_timeout=true`, and `stop_on_training_pass=true`; coder metadata still contains internal adaptive/recovery knobs, including a 900-second adaptive first-stage setting.

## Measured subset

| metric (deduplicated task stage) | recovery coder27 | autonomous27 | autonomous / coder |
|---|---:|---:|---:|
| recorded task seconds | 2925.74 | 7113.18 | 2.43x |
| input tokens | 1,202,934 | 2,242,454 | 1.86x |
| output tokens | 186,076 | 429,559 | 2.31x |
| total recorded tokens | 1,389,010 | 2,672,013 | 1.92x |
| model steps | 56 | 116 | 2.07x |
| tool events | 67 | 127 | 1.90x |
| reasoning characters | 423,010 | 879,063 | 2.08x |
| final content characters | 47,674 | 80,126 | 1.68x |
| source-write tool events | 4 | 12 | 3.00x |
| tool error events | 5 | 2 | 0.40x |

Per task, coder27 versus autonomous27 recorded seconds, tool events, and reasoning characters were:

- `16b78196`: 1,418.94 vs 4,502.38 seconds; 35 vs 87 tool events; 211,260 vs 597,224 reasoning characters.
- `4c7dc4dd`: 1,299.67 vs 1,956.03 seconds; 25 vs 27 tool events; 186,250 vs 216,179 reasoning characters.
- `58490d8a`: 207.13 vs 654.77 seconds; 7 vs 13 tool events; 25,500 vs 65,660 reasoning characters.

Selected status flags are `16b78196` source=True train=True/True candidate=True; `4c7dc4dd` source=True train=True/True candidate=False; `58490d8a` source=True train=True/True candidate=True for coder27 and `16b78196` source=True train=True/True candidate=False; `4c7dc4dd` source=True train=True/True candidate=True; `58490d8a` source=True train=True/True candidate=True for autonomous27. These are training/delivery fields only; the report makes no correctness claim. The selected coder rows used pseudocode handoff digest `9c2a76ce4863183f8c500d1ce56093bef4e683be3a9ab0655066d28b8ed2a0e9`. The selected autonomous rows had `rlm.enabled=true` but `helper_calls=0`; they used the autonomous artifact-contract path. Those differences prevent a causal speed claim.

## What the traces support

The recovery path recorded less exploration in this current fixed sample, with the largest gap in `16b78196` and the smallest in `4c7dc4dd`. Aggregate time is 2925.74 seconds versus 7113.18; total recorded tokens are 1,389,010 versus 2,672,013. This is evidence for a handoff/context-packaging hypothesis, not proof that the handoff caused the difference.

The sample does not show an instruction or sandbox block. Every selected task wrote a source candidate and passed the training verifier; host/label/network attempt lists are empty in the selected records. Coder tool errors were recoverable: two errors on `16b78196`, two on `4c7dc4dd`, and one on `58490d8a`, followed by completion and training verification. Autonomous `16b78196` had two read/tool errors; the other two selected tasks had none. These observations do not justify loosening permissions.

Artifact delivery is late in the recorded tool sequence for this subset: coder writes occur at event indices `[26, 31]`, `[24]`, `[6]`; autonomous writes occur at `[29, 47, 48, 50, 52, 59, 63, 86]`, `[23, 24, 26]`, `[12]`. The records do not include a reliable first-write wall timestamp, so this establishes sequence position but not a causal wall-clock delay. The generic native continuation sentence, “Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed,” is present in coder `16b78196` and `4c7dc4dd`, and in all three selected autonomous rows. This pattern persists across both paths and is not evidence that the handoff alone removes it. No selected current content was used as a score signal.

## Accounting and censoring limits

Nested `stages[0].model_result.usage` reports `scope=completed_steps_only`, `interrupted_generation_tokens_included=false`, and `reasoning_tokens_separately_reported=false`. The report therefore uses recorded completed-step totals, not a cache-inclusive billing total or a full process cost. The archive does not provide an independent cache-read field in these usage objects.

The coder archive is a moving checkpoint: at this read it has 9 unique tasks of 14 planned, so the fixed sample is completed-task and checkpoint censored. The autonomous archive is complete at 15 unique tasks of 15 planned, but this report uses only three IDs. `stop_on_training_pass=true`, `stop_reason=validated_watch`, and `timed_out=false` appear in every selected row; the coder's internal adaptive/recovery settings remain separate from these outer flags. `returncode=-15` is the recorded post-validation process stop, not a timeout classification. Duplicate query rows were not counted as extra runs. No score, query answer, or correctness field was inspected.

## Next factor

The next major factor suggested by these traces is a matched handoff/context-packaging ablation: keep the autonomous runtime and current artifact contract fixed, add only a frozen pseudocode-style handoff digest, and instrument the first successful `solver.py` write with a sequence number and monotonic timestamp. Compare delivery time, tool events, completed-step tokens, and training verification on the same task IDs. Keep the already queued early-hypothesis and native-compaction factors fixed for that comparison. This isolates whether a compact prior hypothesis reduces exploratory repetition; the present cross-run sample cannot establish that on its own.

Machine-readable metrics and source hashes: [/home/jcole75/arc2026/docs/experiments/opencode_pseudocode_recovery_coder27_vs_autonomous27_subset_audit_20260909.json](/home/jcole75/arc2026/docs/experiments/opencode_pseudocode_recovery_coder27_vs_autonomous27_subset_audit_20260909.json).
