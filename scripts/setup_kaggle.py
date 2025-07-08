#!/usr/bin/env python3
"""
Setup script for Kaggle environment
Copies all necessary files to /kaggle/working
"""

import os
import shutil
import sys
from pathlib import Path

def setup_kaggle_environment():
    """Setup the Kaggle working directory with all necessary files."""
    
    # Source and destination paths
    src_dir = Path(__file__).parent
    kaggle_working = Path('/kaggle/working')
    
    print("Setting up Kaggle environment...")
    print(f"Source directory: {src_dir}")
    print(f"Destination: {kaggle_working}")
    
    # Create destination directory if it doesn't exist
    kaggle_working.mkdir(parents=True, exist_ok=True)
    
    # Copy main.py
    main_py = src_dir / 'main.py'
    if main_py.exists():
        shutil.copy2(main_py, kaggle_working / 'main.py')
        print("✓ Copied main.py")
    else:
        print("✗ main.py not found!")
        return False
    
    # Copy modules directory
    modules_src = src_dir / 'modules'
    modules_dst = kaggle_working / 'modules'
    
    if modules_src.exists():
        # Remove existing modules directory if it exists
        if modules_dst.exists():
            shutil.rmtree(modules_dst)
        
        # Copy the entire modules directory
        shutil.copytree(modules_src, modules_dst)
        print("✓ Copied modules directory")
        
        # List copied modules
        for module_file in modules_dst.glob('*.py'):
            print(f"  - {module_file.name}")
    else:
        print("✗ modules directory not found!")
        return False
    
    # Copy requirements.txt if it exists
    requirements = src_dir / 'requirements.txt'
    if requirements.exists():
        shutil.copy2(requirements, kaggle_working / 'requirements.txt')
        print("✓ Copied requirements.txt")
    
    # Set execute permissions on main.py
    main_py_dst = kaggle_working / 'main.py'
    if main_py_dst.exists():
        os.chmod(main_py_dst, 0o755)
    
    print("\nKaggle environment setup completed successfully!")
    print(f"\nFiles available in {kaggle_working}:")
    for item in sorted(kaggle_working.rglob('*')):
        if item.is_file():
            rel_path = item.relative_to(kaggle_working)
            print(f"  {rel_path}")
    
    return True

if __name__ == "__main__":
    success = setup_kaggle_environment()
    sys.exit(0 if success else 1)