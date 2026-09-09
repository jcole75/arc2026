# Retaining the full120 RLM run for later distillation

## Coverage refresh correction (2026-09-08)

The collector previously replaced `RUN_INDEX.json` after each task in a poll,
so a reader could see coverage temporarily fall to one task even though all
immutable archives remained present. It now atomically publishes the index
after the entire poll, including explicit per-task export failures. A regression
test verifies that the previous snapshot remains visible during a refresh and
that errors are not omitted. The seven collector tests pass. This changes local
status publication only; it does not modify the teacher run or existing archives.

The user requested retention while `opencode_rlm_public_eval120_uncapped_20260907` is still generating. We will preserve raw evidence for **all 120 public-evaluation tasks**, including unsuccessful attempts, separately from any future curated training dataset. No training is started by this retention work.

Storage root: `/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907/distillation_archive/`. The mounted 8T volume had 598 GB free at the retention preflight. Model weights and generated datasets must not be staged on the workstation root SSD.

## Reserved tasks

The immutable [retention policy](/home/jcole75/arc2026/eval_out/opencode_rlm_public_eval120_uncapped_20260907/DISTILLATION_RETENTION_POLICY.json) reserves the union of holdout30, the current random15 reference and the newly fixed confirmation15: **55 unique task IDs**. These tasks and their derived augmentations must be excluded from future distillation training under this policy. That leaves **65 potential training tasks**; eligibility does not imply teacher quality or approval to train on every trajectory. The split uses the pre-existing task IDs, not the full120 query scores. All archived tasks remain available for research inspection and reproduction.

Policy SHA256: `43dd626b75a762acd29afab02d903140d180dfaf00b4b393010cb2dcbe13fd65`. Exact challenge-content hashes are included. Whole-task duplicates of reserved tasks are excluded, and final dataset construction must also check content overlap and augmentation lineage. This is a forward-looking learning split, not a claim that these public-evaluation tasks have never previously been evaluated.

## Data to retain

- Native OpenCode messages and parts, including original prompts, reasoning, context summaries, tool calls/results and code revisions. Scope each export to the task's recorded sessions and make a consistent SQLite backup rather than copying a live database without its WAL.
- Final executable source, per-stage records, immutable training-verifier evidence, protocol audit and helper/REPL journals. Retain unsuccessful trajectories for diagnosis and possible preference construction rather than silently deleting them.
- Exact frozen generation bundle, task challenges without query outputs, seeds, prompts, model/runtime settings, timestamps and incomplete-token accounting flags.
- Checksummed task archive receipts, coverage inventory, the teacher tokenizer and chat template. Exclude caches, authentication/config directories and unrelated host files.

Query solution files and host score files are kept separate and are not training payloads. Collecting the source records does not authorize a future dataset builder to ingest every field blindly. Task IDs, provenance, chosen target type and role boundaries must remain explicit.

## Saved teacher provenance

`TEACHER_RUNTIME_PROVENANCE.json` records the actual serving container, immutable Docker image ID, server command, model path, model config, generation config, tokenizer config, chat template and weight-index hashes. Its SHA256 is `508e1055b774c9729a55b3b64624ca8e9326f56529fb213fc3062fc3549ad2e9`. The exact tokenizer payload is retained separately. Large weight tensors have not been re-hashed during active inference; model pretraining contents remain unknown.

The source model directory is `/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4`. This record identifies the actual teacher configuration; it does not equate a configured model name with a full weight-content audit.

## Curation later

Training-pair verification alone is insufficient: the completed random15 reference passed supplied examples on all tasks but did not solve every query. Preserve complete evidence now, then assess executable correctness, protocol compliance, unsupported hardcoding, useful reasoning, and justified training-only generalization checks before choosing SFT targets. Keep code-only, concise reasoning, tool-use and negative/revision examples distinguishable. Freeze the dataset and selection policy before evaluating a trained checkpoint on the reserved tasks.

The archival worker is independent of inference and checkpoint scoring. It should archive tasks only after terminal records exist, skip already verified immutable archives, retry interrupted transfers safely and publish its actual coverage. A final completeness check is required after full120 finishes; an installed collector alone does not prove that every task was preserved.

## Initial immutable data snapshot

At 2026-09-08 03:23 UTC, a coherent source-records snapshot was durably published for **10 completed tasks / 17 query records**, totaling 12,250,370 bytes. It contains prompts, recovered reasoning, tool traces, final source, stage settings and protocol audit. The snapshot is bound to the submission through the evaluator's checkpoint hash and records SHA256 `de9cc689ea4045b3dc08acbeb70d40acb9e55279625310f8b496db9bff9a46dd`. It is retained under `distillation_archive/source_records_snapshots/` with a separate immutable coverage receipt.

The exact tokenizer payload (19,989,325 bytes) was copied and verified against the live teacher hash; 18 frozen generation-bundle files were copied. The per-task native SQLite collector is additional preservation beyond this initial snapshot. Its eventual coverage must be verified separately.

## Collector verification (2026-09-08 03:34 UTC)

The first-task smoke and managed collector are verified. The smoke export used the remote read-only SQLite transaction and returned `source_integrity=ok`, one scoped session, 24 messages and 79 parts for task `135a2760`; its immutable manifest, receipt and deterministic trajectory tar all re-verify by SHA256. The managed watcher is enabled as `arc-opencode-rlm-distillation-archive-20260908.service` with PID `308321`, `Nice=10` and `ionice=idle`, running `scripts/archive_opencode_rlm_completed_tasks.py --watch --interval-seconds 30`. It performs no model or GPU work and does not write to the remote run.

At this receipt, local records cover **11 terminal tasks / 18 query records**. All 11 have verified `COMPLETE.json` markers and pass the full manifest, payload, filtered-native SQLite and trajectory-tar hash checks. The immutable task archives contain 286 evidence files totaling 37,075,365 bytes plus 3,952,640 bytes of filtered native SQLite exports (11 sessions, 235 messages and 822 parts). The copied native workspace files are limited to the allowlist and exclude `.cache`, `.config`, `.home`, credentials, query solutions and host score files. `RUN_INDEX.json` is a mutable convenience view; per-task receipts are authoritative.

The source RLM run remains live, so this is an interim coverage receipt rather than a full120 completion claim. The watcher continues polling and will archive later terminal tasks, retrying stale record sync or export failures. A final receipt still requires all 120 policy-listed task records and successful per-task verification, or an explicit source failure must be recorded as partial.

## Early source-candidate capture (2026-09-08 03:54 UTC)

The separate `arc-opencode-rlm-early-source-capture-20260908.service` watcher
now polls all 120 policy-listed scratch workspaces over read-only SSH. It
captures only a stable, nonstub `solver.py`, keyed by its SHA256 and bound to
the task ID, remote path/stat, read-only native session IDs and local observed
time. Candidate files, receipts and complete markers are published
content-addressably with fsynced temporary files and an atomic hard-link; an
interrupted write cannot expose a partial immutable candidate or block a retry.
The watcher runs at low priority (PID 322492 at this receipt; `Nice=10`, I/O
class `idle`) and does not restart or write to the solver host.

The first live smoke capture is task `271d71e2`: 6,764 bytes,
`e643893fefc81d018266595a2826e99f02b841f9411f6ad722618309a68a23af`, observed
at 2026-09-08 03:51:58 UTC. Its unchanged frozen training verifier passed all
three supplied training pairs inside a networkless bubblewrap fixture. The
fixture contains only the source, sanitized `train` input/output pairs and the
frozen verifier; test/query inputs, labels, solutions and outputs are never
copied or executed. The resulting receipt still marks the artifact
`early_source_candidate` and sets `prediction_available`, `prediction_checkpoint`
and `score_published` to false.

The first all-task poll found 20 immutable nonstub candidates: 1 passed and 19
failed the training-only verifier. These are source-preservation and diagnostic
results, not public predictions or scores. `RUN_INDEX.json` is a mutable
convenience view; each candidate's complete marker and receipt are authoritative.
The collector now derives `records_terminal_at_observation` from a stable,
read-only metadata pass over the **remote** `pilot/records.json` taken in the
same SSH scan as the source. It returns only task IDs, explicit test-index
coverage and a completion flag; no record contents, query inputs, predictions,
or labels leave the remote host. The receipt also preserves the older local
sync result as `local_records_terminal_at_observation` for diagnostics. If the
remote metadata file is missing, changing during the read, or malformed, the
terminal field is `null` with source `unknown`, rather than inheriting a
possibly stale local answer. A complete records row at scan time still does
not establish when the source was generated.

The name `early_source_candidate` describes a captured nonstub `solver.py`
source artifact only. It is not proof that the source was written before the
task became terminal, and it is never a prediction checkpoint. Historical
receipts created before the remote metadata change retain their immutable
contents; their terminality-at-capture is unknown unless a contemporaneous
remote metadata snapshot exists. A later timing audit must therefore report
`unknown` rather than promote those legacy local-only booleans.

Historical capture timing was audited in the immutable
`early_source_candidates/TIMING_AUDIT_20260908.json` receipt. It contains
remote records metadata limited to task IDs, explicit test-index coverage and
completion flags, plus a diagnostic session-update ordering proxy. There was
no contemporaneous remote records snapshot saved with the older captures, so
`records_terminal_at_capture` is deliberately `unknown` for all of them,
including the 6,764-byte `271d71e2` source observed at 03:51:58 UTC. Its
remote session-update proxy precedes capture, but that is not a records
terminal marker and does not prove preterminal generation. The audit is
therefore evidence against overclaiming early-answer timing rather than a
promotion of any candidate.

The updated collector stores the remote metadata with new receipts and keeps
the legacy local-only field separately. This prevents a lagging workstation
sync from changing a source artifact into a claimed preterminal answer.

This collector closes the source-retention gap only. It deliberately does not
apply a candidate to test inputs, execute or score queries, publish a
prediction checkpoint, or feed any result back to the live model. A future
experimental harness would need a separate host-side provisional-answer path
with its own training-only/provenance boundary to measure answer quality before
the evaluator's final task record becomes available.

## Native trace completeness correction and recovery

A complete archive marker proves the receipt and included files verify; it does not by itself prove a full native trajectory was retained. The failed-closed task `d35bdbdc` lost stage/session fields in its published failure records, so its first archive correctly reported native export `not_available` and held only failure metadata. The task-specific remote database still existed. On 2026-09-08, a read-only recovery bound its training fixture to the frozen challenge and retained the one scoped native session: 77 messages and 291 parts.

The supplemental archive is under `distillation_archive/recovered_native/tasks/d35bdbdc/`. Its manifest and payload verify independently. The original archive remains unchanged, and the supplement is explicitly protocol-unclean, diagnostic-only, and ineligible for source training or public predictions. See `opencode_rlm_d35_native_recovery_audit_20260908.md` for the exact receipts. Future coverage reporting must distinguish archive integrity, native trace completeness, protocol status, and training eligibility.


## Archive classification implemented

The collector now keeps archive integrity separate from retained trace availability and dataset eligibility. New immutable manifests, receipts, and completion markers bind an identical `evidence_classification` object. `trace_completeness=scoped_native` means that a scoped SQLite export contains message and part rows; it does not claim that interrupted provider generations or every token were captured. `records_only` explicitly identifies archives without that export. Protocol status is `clean` only when every archived query record explicitly reports a clean audit; false takes precedence, and missing or malformed flags remain unknown.

Every item remains `source_training_eligible=false` until a separate dataset quality and content-overlap audit approves a frozen learning corpus. `potential_training_split_member` records only split membership, with reserved panels taking precedence. No query score is used by this classification. Existing immutable archives are not rewritten: the mutable run index projects their classification from manifest-bound archived records and native receipts, and reports aggregate availability counts. Receipt-and-policy-bound caching avoids rereading large trajectories on subsequent polls.

The first activated index classified 107 original archives as 106 scoped-native/clean and one records-only/unclean, with zero training-approved items and no archive errors. All 107 original COMPLETE marker hashes remained unchanged. The separately recovered diagnostic archive for d35bdbdc remains separate. Fourteen focused tests pass, including missing/contradictory audit flags, reserved split precedence, immutable projection despite changed live records, receipt mismatch rejection, and policy-cache invalidation. Implementation and activation evidence are retained under `eval_out/opencode_rlm_public_eval120_uncapped_20260907/ARCHIVE_CLASSIFICATION_*.json`.

Only the existing archive collector was restarted. No GPU process, model setting, frozen run bundle, task receipt, or training split was changed. An unrelated broad archive search left by the feasibility audit was identified and stopped; that search had caused disk contention during the first revalidation.
