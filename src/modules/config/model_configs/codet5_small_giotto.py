from __future__ import annotations

import copy
import importlib

from . import codet5_small as _base_module
from ._codet5_giotto_common import apply_codet5_giotto_profile, resolve_hf_or_kaggle_path


_base_module = importlib.reload(_base_module)

MODEL_PATH = resolve_hf_or_kaggle_path(
    "CODET5_SMALL_MODEL_PATH",
    "/kaggle/input/codet5_small",
    "Salesforce/codet5-small",
)
DEFAULT_ACTIVE = False

MODEL_CONFIG = apply_codet5_giotto_profile(
    copy.deepcopy(_base_module.MODEL_CONFIG),
    model_label="CodeT5-small",
)
