# Submission and Scoring Verification

Last updated: 2026-05-26.

This note documents the end-to-end checks for `submission.json` writing and
local scoring.

## Contest Format

The ARC Prize 2026 ARC-AGI-2 page says each submission should predict exactly
two outputs for every test input grid, and the final score is the average across
all task test outputs:

- https://arcprize.org/competitions/2026/arc-agi-2

The local validator now enforces the file shape used by the competition:

```json
{
  "challenge_id": [
    {
      "attempt_1": [[0]],
      "attempt_2": [[0]]
    }
  ]
}
```

For each challenge ID, the list length must match the number of test input
items / solution outputs. Each row must contain exactly `attempt_1` and
`attempt_2`, and each attempt must be a rectangular 1x1 to 30x30 grid with
integer cells in `[0, 9]`.

## Scoring Modes

The scorer now reports both:

- `official_top2_score` / `official_score`: exact top-2 average over all test
  outputs in the written `submission.json`.
- `overall_top2_score`: legacy challenge-weighted score, where multi-test
  challenges contribute one total point split across their test items.

This distinction matters for ARC-AGI-2 evaluation, which has 120 challenge IDs
and 172 test outputs in the local public evaluation files.

## Regression Tests

Focused verification command:

```bash
PYTHONPATH=. python3 -m pytest -q \
  src/tests/test_submission_scoring_e2e.py \
  src/tests/test_kaggle_basename_fix.py \
  src/tests/test_consensus_synthesis.py \
  src/tests/test_pipeline_scoring_scope.py
```

Current result:

```text
15 passed
```

Coverage from `src/tests/test_submission_scoring_e2e.py`:

- Writes a toy ARC-AGI-2-style multi-test submission to disk, reloads the JSON,
  and verifies every challenge/test row is present.
- Computes an independent official item-level reference score and checks it
  against `official_top2_score`.
- Cross-checks the same written file with the external NVARC notebook
  `ArcDataset.validate_submission` scorer for the legacy challenge-weighted
  score.
- Mutates the saved `submission.json` after writing and verifies official top-2
  scoring follows the file on disk, not the in-memory prediction/vote pool.
- Verifies missing submission rows remain in the official test-output
  denominator instead of inflating a partial file's score.
- Builds an empty submission for the real ARC-AGI-2 public evaluation files and
  verifies it contains 120 challenge IDs and 172 test rows.
- Runs consensus synthesis on a multi-test challenge and verifies the final
  submission still preserves all test item rows.
- Checks that ensemble aggregation preserves candidates independently for each
  split test key and excludes disabled later models.
