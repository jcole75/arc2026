# Augmentation Test & Visualization Guide

Clean, minimal pointers for running and interpreting the augmentation tests. Legacy notes and verbose bullets have been removed.

## Core Test Scripts

- test_augmentation_visualization.py
  - Purpose: Quick, visual sweep across enabled augmentations on a few tasks.
  - Run: `python -m src.tests.test_augmentation_visualization --num-tasks 1 --num-augs 1`

- test_combine_augmentation_visualization.py
  - Purpose: Visual check for combine (adjacent boards of the same task) across methods.
  - Run: `python -m src.tests.test_combine_augmentation_visualization --num-tasks 2`

- test_combine_decoder_voting.py
  - Purpose: Encode→Decode cycle + multi-prediction voting for combine. Produces an HTML report.
  - Run: `python -m src.tests.test_combine_decoder_voting --num-tasks 1 --output-dir combine_decoder_voting_test`

- test_mixup_combine_decoder_voting.py
  - Purpose: Encode→Decode→Vote for mixup_combine (adjacent boards from different tasks). Verifies per-split routing and ensures voting is per original task (no cross-task voting). Produces HTML.
  - Run: `python -m src.tests.test_mixup_combine_decoder_voting --num-tasks 2 --output-dir mixup_combine_decoder_voting_test`

## Outputs

- All decoder/voting tests generate self-contained HTML reports in the chosen output directory.
- Reports include original vs combined task views, the mock combined output (as output-only), decoded splits, and final per-split voting results.

## Notes on Consistency

- When aug_before_with='geometric_color' is enabled, a single geometric+color transform is applied consistently across all board pairs within a single combined riddle.
  - Applies to combine and mixup_combine (uniform pre-aug; decoder stores and reverses the inverse).

## Tips

- Use `--num-tasks 1` for a fast sanity check; increase for broader coverage.
- Add `--output-dir <dir>` to keep reports separate across runs.
- The tests read the current AUGMENTATION_CONFIG, so changes there reflect immediately in the reports.
