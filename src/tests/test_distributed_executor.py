#!/usr/bin/env python3

import os
import sys


project_root_path = os.path.join(os.path.dirname(__file__), "..", "..")
if project_root_path not in sys.path:
    sys.path.insert(0, project_root_path)


from src.modules.distributed_executor import _single_process_cuda_visible_devices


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

