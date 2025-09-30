# Agent Notes

- After making code changes, always run `ruff check src tests scripts tools` to catch style and lint regressions before committing or pushing updates.
- Use `ruff --fix` on targeted modules when the report highlights autofixable offenses, then re-run `ruff check` to confirm a clean result.
- When time allows, follow `make run-test` (or the relevant smaller suite) so functional regressions are caught alongside lint fixes.
