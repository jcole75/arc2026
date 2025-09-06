# Notebooks

## Recommended: notebooks/arc2025_simple.ipynb

This notebook runs the pipeline using only environment settings (no embedded config code).

- Edit the first cell to set env vars (or provide them via Kaggle UI). The refactored config reads `.env` and process env.
- Defaults:
  - Uses `/kaggle/input/arc-1-5-json/challenges.json` when available.
  - Falls back to `src/tests/test_data.json` locally for quick smoke tests.

Key outputs on Kaggle:
- Submission file: `/kaggle/working/submission.json`
- Scoring visuals: `/kaggle/working/scoring_visualizations/scoring_report.html`
- Run logs (JSON): `/kaggle/working/run_logs/`

## Deprecated: mindsai-2025.ipynb

The original notebook included extensive inline configuration. It now contains a header directing you to the simplified notebook above.

