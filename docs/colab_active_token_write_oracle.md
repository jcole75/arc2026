# Colab reproduction: conservative active-token write oracle

The versioned ZIP bundle contains the DRM source, the seed-42 step-250 active
checkpoint, the 20-task ARC-AGI-1 development subset, registered protocols,
tests, and compact local result ledgers.

In Google Colab with a T4 runtime:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Copy or locate `active_token_write_oracle_bundle_v3.zip` in My Drive, then:

```bash
%cd /content
!unzip -q "/content/drive/MyDrive/active_token_write_oracle_bundle_v3.zip" -d active_token_write_oracle
%cd /content/active_token_write_oracle
!pip install -q -r requirements.txt
```

Verify mechanics and analysis:

```bash
!python -m pytest tests/test_active_token_workspace.py tests/test_analyze_active_token_write_oracle.py tests/test_summarize_active_token_write_program.py -q
```

Reproduce the registered three-batch screen:

```bash
!python scripts/run_active_token_write_oracle.py \
  --checkpoint checkpoints/active_token_seed42_step250 \
  --data-path data/arc1_smallest20_aug4 \
  --output-root results/colab_write_oracle_screen \
  --max-eval-batches 3 \
  --authorized

!python scripts/analyze_active_token_write_oracle.py \
  --root results/colab_write_oracle_screen
```

The registered local result stopped before imitation and reinforcement
learning because both screen-passing sites failed full-cohort confirmation.
The Colab reproduction should be treated as a deterministic portability check,
not as a new hyperparameter search.
