# Encoding experiment setup correction

The initial service `arc-opencode-board-encoding-development-20260905.service` was stopped after identifying setup defects, before reading any query labels. Its artifacts remain preserved in their original NFS directory. The service is inactive and its owned model container stopped successfully.

The first panel builder excluded only accepted training rows, leaving eight previously collected but rejected tasks in development. The corrected builder excludes all 36 tasks from pilot, collection16, and next16, plus both original encoding panels in full. Collection evidence is the prior pilot split, collection16 manifest, and next16 `collection_slice.json` (the copied next16 collection_manifest is stale). This is a bounded historical exclusion, not proof of pretraining or mechanism independence.

The initial patch changed the default digit prompt header. The corrected digit path restores the original bytes; letter paths add only their representation legend and integer execution explanation. Model-facing workspace README boards now use the same encoding as the initial prompt. Training fixtures, feedback, Python input/output, and output serialization remain integer based in every arm. This experiment measures initial/readme board representation within the normal integer-tool workflow.

The initial systemd invocation omitted User=ubuntu and a RuntimeMaxSec bound. The replacement service must explicitly set User=ubuntu and RuntimeMaxSec=8h. Frozen original bundles will not be modified. Use new retry1 panel, runtime, and run identities.

The previous claim that existing callers remained byte-compatible was incorrect until the default-header correction. The unchanged-seed claim also needs verification against actual captured request payloads; repeated runs alone do not establish paired deterministic seeds.

Validation after correcting defaults and README wiring: 112 tests passed, one skipped in the runner and evaluator suites. Further admission checks and the corrected GPU launch remain pending.

## Corrected launch and continuation verified

The retry1 development service is now active as `ubuntu`, with the eight-hour bound. It runs digits, lowercase, and uppercase in each of two replicates, with request seeds 20260905 and 20260906. The frozen development bundle manifest hashes to `2decbf9339bc34e06761313d415d22abeae11339831f79894b4a9a836890b69c`; the runtime manifest hashes to `272a8164d0160f5720c63dd468464331cdbd835ee3f361b890d556f395f6fce2`. The first 50 digit-control requests all carried seed 20260905. Nine exact initial prompts and nine training-only integer workspaces passed a live, label-free check.

The local service `arc-opencode-board-encoding-coordinator-retry1-20260905.service` is active. Its frozen bundle is `eval_out/opencode_board_encoding_coordinator_retry1_20260905`, whose manifest hashes to `6bd83c28332ce1dfbb47868648adb4681f5a6c2fdcdb5024c1ee3c082af53029`. It waits for successful service termination and all-arm freeze markers, archives the complete evidence under `/media/jcole75/8T/arc2026-runs/opencode-board-encoding-retry1-20260905`, then scores locally and audits the delivered encodings. Query solutions are never copied remotely. At most one qualifying candidate triggers the separately frozen confirmation bundle; no qualifier ends the experiment retaining digits. Confirmation has two paired replicates and a six-hour service bound. Neither stage changes deployment.

The post-correction runner, evaluator, fallback, and assessment test run passed 137 tests with one skipped. Shell syntax and Python compilation checks passed for the continuation scripts. Accuracy remains unscored while development generation is active. The study goal remains active until development and any required confirmation have been assessed.
