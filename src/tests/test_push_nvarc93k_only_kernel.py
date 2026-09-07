from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from types import ModuleType


def load_module() -> ModuleType:
    path = Path(__file__).parents[2] / "scripts" / "push_nvarc93k_only_kernel.py"
    spec = importlib.util.spec_from_file_location("push_nvarc93k_only_kernel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_fallback_push_is_exact_private_offline_l4_recipe() -> None:
    command = MODULE.push_command(
        argparse.Namespace(
            kernel_id=MODULE.KERNEL_ID,
            title=MODULE.TITLE,
            min_remaining_gpu_hours=4.5,
            timeout=43200,
        )
    )
    joined = " ".join(command)
    assert str(MODULE.NOTEBOOK) in command
    assert MODULE.NVARC_MODEL in command
    assert "--offline" in command
    assert "--no-default-datasets" in command
    assert "--machine-shape NvidiaL4" in joined
    assert "--accelerator NvidiaL4" in joined
    assert "--min-remaining-gpu-hours 4.5" in joined


def test_frozen_notebook_has_atomic_partial_submission_watcher() -> None:
    source = MODULE.NOTEBOOK.read_text(encoding="utf-8")
    assert "process = subprocess.Popen" in source
    assert 'subprocess.run([sys.executable, \\"make_submission.py\\"]' in source
    assert "signature != last_signature" in source
    assert MODULE.hashlib.sha256(MODULE.NOTEBOOK.read_bytes()).hexdigest() == (
        MODULE.EXPECTED_NOTEBOOK_SHA256
    )


def test_frozen_notebook_uses_label_safe_visible_sjf() -> None:
    source = MODULE.NOTEBOOK.read_text(encoding="utf-8")
    assert "def visible_task_cells(task):" in source
    assert 'for field in (\\"input\\", \\"output\\")' in source
    assert 'grid = query.get(\\"input\\", [])' in source
    assert "visible_task_cells(data[key])" in source
    assert 'query.get(\\"output\\"' not in source
