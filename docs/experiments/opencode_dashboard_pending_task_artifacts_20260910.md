# Direct-RLM pending task artifacts

The direct-RLM task-detail route now remains useful while a worker is still
running or when the global cutoff censors that worker before \`records.json\`
contains a task record.

The host watcher adds task-specific rsync includes for:

- \`text/pilot/scratch/scratch_<taskid>/solver.py\`
- \`text/pilot/scratch/scratch_<taskid>/training_repl_journal.jsonl\`
- \`.sandbox/*.events.jsonl\`
- \`.sandbox/*.stderr\`
- \`.sandbox/*.stdout\` (including \`*.raw.stdout\`)

The include list is constructed only from task IDs in the validated
prompt-only panel.  The dashboard rejects unsafe IDs, symlinked paths, and
non-regular files, and reads at most 256 KiB per artifact and 1 MiB total per
task.  Databases, caches, configuration, and arbitrary workspace files are
excluded.

When no task record exists, the detail response uses \`status=censored\` after a
terminal marker or \`status=pending\` while the run is live.  It marks the
response \`provisional=true\`, \`scored=false\`, and gives an explicit
\`score_status\`; synchronized source/events/stdout are inspection artifacts,
not predictions or score evidence.  Evaluation solutions are still read only
after a terminal marker, and no query labels are introduced by the fallback.

Focused validation:

\`\`\`text
python3 -m pytest -q \
  tests/test_opencode_rlm_pending_task_artifacts.py \
  tests/test_watch_opencode_rlm_public_run.py
\`\`\`

No service restart, GPU action, remote launch, or run-bundle modification was
performed for this dashboard change.
