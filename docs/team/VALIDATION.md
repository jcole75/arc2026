# Consolidation validation — 19 October 2026

Author: GPT-6 (Codex). Run locally on macOS; no GPU job or submission launched.

- All **226** imported files match their recorded source SHA256 and executable
  mode. Arena import: 175 files; private research import: 51 files. Another 54
  Arena paths were excluded as generated Kaggle outputs/compiled trainer caches.
- All **11** registered masks pass source identity and target-layer/ID validation.
  The audit reports nonuniform masks as incompatible with C23's count contract.
- Existing notebook builders, Flash-Next contracts, imported hard-set generators
  and Q38 safety: **150 passed, 1 skipped, 1 failed**. The failure is
  `test_owned_worker_cleanup_survives_leader_exit`, which requires Linux `/proc`.
  The exact same test fails on the untouched original `arc2026` checkout on this
  Mac. The skipped test requires optional audited source/config fixtures.
- Imported synthesis harness: **6 passed** using the isolated Python environment
  for its sandbox, with Jinja2 installed so the real-template check runs.
- New mask-audit checks: **5 passed**, covering the real 11-mask collection,
  checksum rejection, invalid/duplicate expert IDs and missing target layers.
- Python compilation passed for the audit, imported replay and hard-set modules.
- Whitespace checks pass for new/edited integration files. Imported source retains
  its original whitespace, including existing trailing whitespace.

Commands (environment: `/tmp/arc2-unification-venv`, pytest/numpy/nbformat/Jinja2):

```bash
python -m pytest tests/test_build_notebook.py tests/test_build_notebook_flashnext.py \
  arc2/synth_hardset/test_synth_hardset.py arc2/kaggle_kernel_q38/test_q38_safety.py -q
ARC_SANDBOX_PYTHON=/tmp/arc2-unification-venv/bin/python \
  python -m pytest arc2/synth/test_synth.py -q
python -m pytest tests/test_team_pruning_audit.py -q
python scripts/audit_team_pruning.py
python -m compileall -q scripts/audit_team_pruning.py arc2/synth_hardset arc2/replay
```

The hard-set tests read the 120 public evaluation task JSONs from the existing
`arc-explainer/data/evaluation2` checkout. That dataset is not imported. Other
historical builders may still need their documented external model/data/runtime
assets. Source consolidation does not qualify every old runner on every machine.

L4 throughput, expert saliency, post-training accuracy and Kaggle scores in the
research documents are historical evidence from their cited sources. This change
makes no new GPU performance or quality claim and does not fix the existing
Flash-Next builder memory/cap issues recorded in the shared queue.
