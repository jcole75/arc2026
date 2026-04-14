# Colab Sweeps

Use this when you want to run the NVARC Qwen notebook-runner sweeps on Google Colab instead of your local GPU.

## What this sets up

- a fresh repo checkout under `/content/arc2026`
- persistent `test_reports/` and `logs/` backed by Google Drive
- Kaggle credentials copied into `~/.kaggle/kaggle.json`
- the public Qwen NVARC model cached in Drive, then synced into fast local `/content` storage
- a generated `colab_env.sh` that exports the required runtime env vars

## Prerequisites

1. Start a Colab GPU runtime.
2. Mount Google Drive.
3. Put your Kaggle API token at `/content/drive/MyDrive/kaggle/kaggle.json`.

## One-time bootstrap in the notebook

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
git clone --branch main --single-branch https://github.com/jcole75/arc2026.git /content/arc2026
python /content/arc2026/scripts/setup_colab_nvarc_sweeps.py
```

If you want a different branch:

```bash
python /content/arc2026/scripts/setup_colab_nvarc_sweeps.py --repo-ref your-branch
```

## Run the joint sweep

```bash
cd /content/arc2026
source colab_env.sh
make grid-nvarc-qwen-single-task-joint DRY=1
make grid-nvarc-qwen-single-task-joint REPEAT=2
```

## Run detached inside the Colab runtime

This keeps the notebook cell free while the process runs, but the Colab runtime still has to stay alive.

```bash
cd /content/arc2026
source colab_env.sh
nohup make grid-nvarc-qwen-single-task-joint REPEAT=2 \
  > logs/colab_joint_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

Watch logs:

```bash
tail -f /content/arc2026/logs/colab_joint_*.log
```

## Switch to a different sweep

The same bootstrap works for the other sweep targets:

```bash
make grid-nvarc-qwen-single-task-inference
make grid-nvarc-qwen-single-task-followup
make grid-nvarc-qwen-single-task-lr-lora
```

## Notes

- The model is cached in Drive under `MyDrive/arc2026-colab/model_cache/...` so you do not have to re-download it every session.
- The actual sweep uses the synced `/content/arc2026-models/...` copy because Drive I/O is slower.
- Reports and logs persist in Drive automatically through the symlinked directories.
