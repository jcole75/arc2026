# ARC Submission Observatory

This local dashboard combines the current read-only Kaggle submission list with evidence recovered from Codex automation logs and both active and archived task records.

Build or refresh the SQLite database:

```powershell
python -m tools.submission_dashboard.ingest
```

Start the dashboard (refreshing first):

```powershell
python -m tools.submission_dashboard.app --refresh
```

Then open <http://127.0.0.1:8876>. The database is written to
`artifacts/submission_dashboard/submissions.sqlite` and can also be queried with any SQLite client.

The dashboard's query console accepts one read-only `SELECT` or `WITH` statement and returns at most 500 rows. The refresh action only reads Kaggle and local monitor records; it does not submit or edit anything on Kaggle.
