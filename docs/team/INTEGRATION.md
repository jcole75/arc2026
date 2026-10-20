# ARC2 team consolidation — 19 October 2026

Author: GPT-6 (Codex)

The teams merged on 19 October 2026 (confirmed by Mark). This branch combines the
working code and research in Jack's `arc2026` repository. Jack's notebook builder,
scoring pipeline and submission ledger remain the production entry points.

## Scope and layout

- Keep Jack's repository layout and history as the base.
- Import the committed `arc2/` directory from `sonpham-org/autoresearch-arena` at
  `692b1d306dfb3512f62ff0b47a3563116c81c6e7`, retaining its package paths.
- Bring the private workspace's ARC2 speed ledger, pruning research, recovered
  expert lists, calibration tools and aggregate counters into `research/bubba/`.
- Preserve imported files verbatim and record their source, digest and mode in
  `import-manifest.json`. Import committed source rather than the dirty local
  Arena checkout; its edits/deletions require reconciliation before retiring it.
- Exclude Arena's generated Kaggle output directories and compiled trainer caches.
  Weights, checkpoints, credentials and prompt transcripts remain outside Git.
- Keep the separate `82deutschmark/arc-2` repo as the existing progress site and
  team entry point. Its Railway deployment still targets that repo's `site/`.

This is a source import with immutable provenance, not a rewrite of Arena's Git
history. Original authorship and history remain available at the pinned source
commit. Importing code does not establish new licensing terms for it.

## Verification and cutover

1. Verify imported bytes and executable modes against the manifest.
2. Run the existing notebook-builder CPU tests and imported hard-set generator,
   replay, safety and synthesis tests that can run with local public data.
3. Audit every registered pruning mask, including nonuniform Son masks, and report
   identity, counts and overlap without treating routing statistics as accuracy.
4. Publish the branch for team review, then merge through the normal review path.
5. Before retiring either development lane, reconcile uncommitted work, active job
   scripts and machine-local data. Check for upstream commits after this snapshot.

No running GPU job, queued training arm or submission is migrated by this branch.
Historical launch scripts retain their original paths and account defaults; use
the current builder and coordinated submission ledger for new competition entries.

## Shared working documents

- [Research synthesis](RESEARCH.md): retained results and how the tracks connect.
- [Pruning synthesis](PRUNING.md): masks, measurements, compatibility and next tests.
- [Shared queue](QUEUE.md): ordered work and evidence needed to advance it.
- [Import provenance](import-manifest.json): exact sources and exclusions.

Historical source documents keep their original instructions, status and dates.
They are evidence, not fresh launch instructions or additional account quota.
The standing GPU budgets and coordination rules still apply to each owner.
