# ARC OpenCode GH200 baseline aggregate

`scripts/aggregate_arc_taskgroup_dashboards.py` combines an explicit list of
non-overlapping grouped-dashboard JSON files. It is read-only with respect to
the evaluated runs and does not contact a GH200, model server, or Kaggle.

The default policy rejects duplicate task IDs, completed tasks without a clean
protocol audit, non-65K/32K runs, tool-first or precommit-fed runs, and either
reconciliation mode. Partial tasks remain visible and count as zero until their
whole shared-transform task completes. The tool independently recomputes exact
top-1/top-2 matches and official fractional task-macro scoring from the saved
grids.

## Final-coverage command

Use only the authoritative, disjoint source dashboards. Keep each path on the
command line so the resulting JSON records exact provenance:

```bash
python3 scripts/aggregate_arc_taskgroup_dashboards.py \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-baseline-cap4-code32k-c4-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-baseline-cap4-code32k-c4-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-baseline8k-fresh-cap2-code32k-c2-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-baseline8k-code32k-freshcap4-c4-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-baseline8k-code32k-freshcap4-c4-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-baseline8k-code32k-freshcap4b-c4-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-baseline8k-code32k-freshcap4c-c4-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-toolcontrol8k-code32k-cap2-c2-20260826.json \
  /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-baseline8k-code32k-finalcoverage-c2-20260826.json \
  --output-json /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-production-baseline-finalcoverage.json \
  --output-html /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-production-baseline-finalcoverage.html
```

Do not use `--allow-settings-mismatch` or `--allow-unclean-completed` for the
reported production score. Those switches exist only for explicitly labelled
diagnostic comparisons.
