#!/usr/bin/env python3

import os
import sys


project_root_path = os.path.join(os.path.dirname(__file__), "..", "..")
if project_root_path not in sys.path:
    sys.path.insert(0, project_root_path)


from src.modules.distributed_executor import (
    _single_process_cuda_visible_devices,
    _unique_train_data_disk_path,
    _use_accelerate_launcher_for_training,
)


def test_single_process_cuda_visible_devices_masks_multi_gpu_host():
    assert _single_process_cuda_visible_devices(
        num_processes=1,
        detected_gpu_count=2,
        current_visible_devices=None,
    ) == "0"


def test_single_process_cuda_visible_devices_respects_existing_mask():
    assert _single_process_cuda_visible_devices(
        num_processes=1,
        detected_gpu_count=2,
        current_visible_devices="1,0",
    ) == "1"


def test_single_process_cuda_visible_devices_noop_for_multi_process():
    assert _single_process_cuda_visible_devices(
        num_processes=2,
        detected_gpu_count=2,
        current_visible_devices="0,1",
    ) is None


def test_single_process_training_bypasses_accelerate_by_default(monkeypatch):
    monkeypatch.delenv("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING", raising=False)

    assert _use_accelerate_launcher_for_training(1, {}) is False


def test_single_process_training_can_opt_into_accelerate(monkeypatch):
    monkeypatch.setenv("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING", "1")

    assert _use_accelerate_launcher_for_training(1, {}) is True
    assert _use_accelerate_launcher_for_training(1, {"use_accelerate_for_single_process": False}) is False


def test_multi_process_training_uses_accelerate(monkeypatch):
    monkeypatch.delenv("ARC_USE_ACCELERATE_FOR_SINGLE_PROCESS_TRAINING", raising=False)

    assert _use_accelerate_launcher_for_training(2, {}) is True


def test_unique_train_data_disk_path_is_sibling_of_reload_path():
    path = _unique_train_data_disk_path("/tmp/model_fine_tuned_giotto/run_1/abc123", {})
    assert path.startswith("/tmp/model_fine_tuned_giotto/run_1/")
    assert "abc123__train_dataset_prepared__pid" in path


def test_unique_train_data_disk_path_allows_explicit_override():
    assert _unique_train_data_disk_path(
        "/tmp/model_fine_tuned_giotto/run_1/abc123",
        {"train_data_disk_path": "/tmp/custom_train_ds"},
    ) == "/tmp/custom_train_ds"
