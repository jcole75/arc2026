from __future__ import annotations

from pathlib import Path
import shutil
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import upload_to_kaggle  # noqa: E402


def test_drm_optimizer_module_is_staged_in_kaggle_payload() -> None:
    relative_path = "drm/DenoisingRecursionModels/drm_optimizers.py"

    assert relative_path in upload_to_kaggle.DRM_RUNTIME_PATHS
    assert relative_path in upload_to_kaggle.DRM_REQUIRED_RUNTIME_FILES

    payload = upload_to_kaggle.create_dataset_archive(
        "jcole75/test-arc2026-solution-code",
        include_paths=(relative_path,),
    )
    try:
        staged = payload / relative_path
        assert staged.read_bytes() == (PROJECT_ROOT / relative_path).read_bytes()
    finally:
        shutil.rmtree(payload)
