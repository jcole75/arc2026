"""
Utility functions module for ARC Prize 2025 solution
Contains helper functions and setup utilities
"""

import os
import sys
import shutil
import torch.multiprocessing as mp
from typing import List

def setup_multiprocessing():
    """Setup multiprocessing start method."""
    try:
        if mp.get_start_method(allow_none=True) is None:
            mp.set_start_method('spawn', force=True)
    except RuntimeError as e_mp:
        print(f"Note: Multiprocessing context issue: {e_mp}. Proceeding.", file=sys.stderr)
        pass

def cleanup_directories(paths: List[str]):
    """Clean up specified directories."""
    for path in paths:
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
                print(f"Cleaned up directory: {path}")
            except OSError as e:
                print(f"Warning: Failed to remove directory {path}: {e}", file=sys.stderr)