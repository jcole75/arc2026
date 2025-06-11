"""
Utility functions module for ARC Prize 2025 solution
Contains helper functions and setup utilities
"""

import os
import sys
import shutil
import zipfile
import subprocess
import torch.multiprocessing as mp
from pathlib import Path
from typing import List, Tuple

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

def setup_kaggle_environment() -> Tuple[bool, bool]:
    """
    Setup code from Kaggle dataset and display environment information.
    Returns (code_setup_success, is_kaggle)
    """
    is_kaggle = os.path.exists('/kaggle')
    
    print(f"🌍 Environment: {'Kaggle' if is_kaggle else 'Local'}")
    
    # Display GPU information
    if is_kaggle:
        # Check TPU first
        try:
            import jax
            tpu_devices = len(jax.devices())
            if tpu_devices > 0:
                print(f"  - TPU devices: {tpu_devices}")
            else:
                # Fall back to GPU check
                gpu_info = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True)
                print(f"  - GPUs: {gpu_info.stdout.strip() if gpu_info.returncode == 0 else 'None detected'}")
        except ImportError:
            # No JAX, check GPU
            gpu_info = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True)
            print(f"  - GPUs: {gpu_info.stdout.strip() if gpu_info.returncode == 0 else 'None detected'}")
    
    print(f"  - Working directory: {os.getcwd()}")
    
    if not is_kaggle:
        return False, is_kaggle
    
    # Setup code from dataset (Kaggle only)
    code_setup_success = copy_code_from_dataset()
    
    # Add src directory to Python path
    src_path = Path('/kaggle/working/src')
    if src_path.exists() and str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
        print(f"✓ Added src path: {src_path}")
    
    # Verify files are available
    main_py_path = Path('/kaggle/working/src/main.py')
    modules_dir = Path('/kaggle/working/src/modules')
    
    if main_py_path.exists():
        print(f"✓ Main script found: {main_py_path}")
    else:
        print(f"❌ Main script not found: {main_py_path}")
    
    if modules_dir.exists():
        module_files = list(modules_dir.glob('*.py'))
        print(f"✓ Modules directory found with {len(module_files)} Python files")
    else:
        print(f"❌ Modules directory not found: {modules_dir}")
    
    return code_setup_success, is_kaggle

def copy_code_from_dataset() -> bool:
    """Copy code files from Kaggle dataset to working directory"""
    dataset_path = Path('/kaggle/input/arc2025-solution-code')
    working_path = Path('/kaggle/working')

    if not dataset_path.exists():
        print("⚠️  Dataset not found. Using local files if available.")
        return False

    print(f"\n📦 Copying code from dataset: {dataset_path}")

    # Files to copy directly
    direct_files = [
        'requirements.txt',
        'README.md',
        '.gitignore'
    ]

    copied_count = 0

    # Copy direct files
    for item_name in direct_files:
        src_path = dataset_path / item_name
        dst_path = working_path / item_name

        try:
            if src_path.is_file():
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)
                print(f"  ✓ Copied file: {item_name}")
                copied_count += 1
        except Exception as e:
            print(f"  ❌ Failed to copy {item_name}: {e}")

    # Handle src.zip (created by --dir-mode zip)
    src_zip_path = dataset_path / 'src.zip'
    if src_zip_path.exists():
        try:
            print(f"  📦 Extracting src.zip...")
            with zipfile.ZipFile(src_zip_path, 'r') as zip_ref:
                zip_ref.extractall(working_path)

            # Verify extraction
            src_dir = working_path / 'src'
            if src_dir.exists():
                file_count = len([f for f in src_dir.rglob('*') if f.is_file()])
                print(f"  ✓ Extracted src/ directory ({file_count} files)")
                copied_count += 1
            else:
                print("  ❌ src/ directory not found after extraction")

        except Exception as e:
            print(f"  ❌ Failed to extract src.zip: {e}")

    # Fallback: Check for direct src directory
    elif (dataset_path / 'src').exists():
        try:
            src_path = dataset_path / 'src'
            dst_path = working_path / 'src'

            if dst_path.exists():
                shutil.rmtree(dst_path)
            shutil.copytree(src_path, dst_path)
            file_count = len([f for f in dst_path.rglob('*') if f.is_file()])
            print(f"  ✓ Copied directory: src/ ({file_count} files)")
            copied_count += 1
        except Exception as e:
            print(f"  ❌ Failed to copy src directory: {e}")
    else:
        print("  ❌ No src.zip or src/ directory found in dataset")

    print(f"📋 Setup complete: {copied_count}/{len(direct_files) + 1} items from dataset")
    return copied_count > 0

def display_working_directory_contents():
    """Display contents of working directory for debugging"""
    working_path = Path('/kaggle/working')
    if not working_path.exists():
        working_path = Path('.')
    
    print(f"\n📁 Working directory contents:")
    working_files = list(working_path.glob('*'))
    for f in sorted(working_files):
        if f.is_dir():
            file_count = len([x for x in f.rglob('*') if x.is_file()])
            print(f"  📂 {f.name}/ ({file_count} files)")
        else:
            print(f"  📄 {f.name}")