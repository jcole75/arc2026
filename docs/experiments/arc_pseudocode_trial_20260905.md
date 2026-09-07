# Pseudocode-first, directly generated ARC grids

User-authorized alternative to executable induction: no code execution and no training verification. The model sees training pairs and query inputs, commits two different object-level pseudocode hypotheses, and then directly generates the grids in one separate request per hypothesis. Each hypothesis covers every query in the task. The second request sees the first candidate and asks for a coherent distinct alternative. One bounded diversity retry is allowed; persistent duplicate second grids are omitted and explicitly counted, never altered programmatically.

Only JSON schema, rectangularity, integer palette, query count, and duplicate checks run. These are output-format checks, not correctness verification. There are no tool definitions, shell/solver workspaces available to the model, or correctness feedback requests. Pseudocode strings and model responses are stored as data and never executed. Query labels remain local for scoring after generation; per-completed-task dashboard scoring remains local and never feeds the learner.

## Frozen experiment

The exact specification is `arc_pseudocode_plan_20260905.json`. Qwen3.8-27B-NVFP4 sees digit boards. Four workers process visible-smallest tasks first. Each task has a 900-second ceiling including all its calls; each arm has 3,600 seconds including model startup. Two replicates run on the same wave-2 training16 and then on the same public evaluation15 outside holdout30. All choices are frozen before these trials. These are reused comparison panels, not new independent confirmation.

Pseudocode call maximum: 8,192 output tokens. Each grid/diversity call maximum: 12,288. Temperature 1.0, top-p .95, top-k 20. Replicate seeds 20260905/20260906, with stage offsets 0/10/20/30. This compares complete approaches with different verification and per-task policies; it does not isolate pseudocode alone causally.

The local coordinator waits for successful completion of the encoding wave-2 coordinator and its COMPLETE receipt. No live encoding job is interrupted or given competing GPU requests. Remote launchers require an idle GPU and the existing owned container to be stopped before starting it, then stop only that container after each arm. No additional model download or rental is involved.

Local service: `arc-pseudocode-coordinator-20260905.service`.

Frozen local bundle: `eval_out/arc_pseudocode_coordinator_20260905`.

Bundle manifest SHA256: `452257ab5fc99075bde8f51de7f7fb7631d57678198467622e811217069093b7`.

Remote bundles: `/home/ubuntu/arc2026-staged/opencode-board-encoding-pseudodev-20260905` and `/home/ubuntu/arc2026-staged/opencode-board-encoding-pseudoeval-20260905`. Both remote manifests were verified after transfer.

Local archive: `/media/jcole75/8T/arc2026-runs/arc-pseudocode-20260905`. Requests, responses, committed hypotheses, usage, output-format failures, duplicate counts, publications, and final submissions are preserved. Cutoff scores use host publication timestamps; these are not claimed to be independent external observations. Final scores are reported separately. Top-1 and top-2 weight tasks equally and average query cases within each task. No deployment or automatic promotion follows.

## Verification and status

Five runner tests cover invalid grids, rejecting query labels, committing pseudocode before grid requests, bounded duplicate retries, persistent-duplicate omission, and stopping after malformed hypotheses. Thirteen dashboard tests pass, including withholding pending query targets for both new panels. No model quality result is claimed from these tests.

The dashboard has separate pseudocode training/evaluation cards and displays committed hypotheses and live model stages. Training-verification cells are blank for this policy because no verifier runs. Token totals use completed API response usage; timed-out requests can lack counters. At setup completion the coordinator was active and all four arms were queued after wave 2. Actual GH200 inference remains pending.
