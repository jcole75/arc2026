# Training Change Ledger

Material training and adapter changes are stored in
[`training_changes.sqlite`](training_changes.sqlite). The database is seeded by
[`scripts/training_changes.py`](../scripts/training_changes.py), which is
idempotent.

```bash
.venv/bin/python scripts/training_changes.py list --model T5Gemma
.venv/bin/python scripts/training_changes.py list --parameter learning_rate
.venv/bin/python scripts/training_changes.py init
```

The ledger records effective date, cumulative step, chunk, model/run scope, old
and new settings, reason, and evidence path. Those step/chunk fields drive the
vertical change indicators in the checkpoint-eval charts. The R64 transition
began from `chunk_0129` at global step `1,612,500`; its continuation starts at
chunk 130 with a fresh optimizer and runs toward 15M examples.
