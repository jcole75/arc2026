# Imported team research

Snapshot: 19 October 2026. Imported from Mark's private `bubba-workspace`, with
file-level provenance in [`docs/team/import-manifest.json`](../../docs/team/import-manifest.json).
Original files are unchanged, including historical dates, paths and operating notes.

Start with the [current research synthesis](../../docs/team/RESEARCH.md) and
[pruning synthesis](../../docs/team/PRUNING.md). Historical "running now" entries
are not live status. Old machine-specific launch scripts require path, runtime,
reservation and account reconciliation before use.

The expert-usage folder includes recovered lists, ranking/protection variants,
aggregate counters and analysis tools. It contains no model weights or training
transcripts. Aggregate calibration counters describe ARC3 game traffic; they
cannot establish ARC2 quality. `raw/stats_full_*` are full-model measurements;
the older `stats_combined.json` is the pruned-hidden-state approximation retained
for comparison by the original analysis script.

The source tools retain their original command-line contracts. `analyze_full.py`
can read the imported counters and manifests directly. `score_son336g.py` writes
analysis files into its input directory, so use a scratch copy when reproducing it.
The domain-analysis tool also needs the original per-domain raw counters, which
were not imported; its saved aggregate report and per-expert summaries are here.
