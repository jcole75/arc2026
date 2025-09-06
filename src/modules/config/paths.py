from __future__ import annotations

import os
from pathlib import Path


def get_data_path() -> str:
    kaggle_path = "/kaggle/input/arc-1-5-json/challenges.json"
    if os.path.exists(kaggle_path):
        return kaggle_path
    project_root = Path(__file__).resolve().parents[3]
    return str(project_root / 'src' / 'tests' / 'test_data.json')


DATA_PATH = get_data_path()
RELOAD_PATH = 'model_fine_tuned'
SUBMISSION_PATH = 'submission.json'
TRAIN_DATA_DISK_PATH = 'train_dataset_prepared'

