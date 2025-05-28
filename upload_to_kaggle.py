#!/usr/bin/env python3
"""
Script to create/update Kaggle dataset with solution code files
Excludes the notebook file and uploads everything else
"""

import os
import sys
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

def setup_kaggle_credentials():
    """Setup Kaggle API credentials"""
    home_dir = Path.home()
    kaggle_dir = home_dir / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    # Copy credentials file
    creds_source = Path(__file__).parent / 'kaggle_credentials.json'
    creds_dest = kaggle_dir / 'kaggle.json'
    
    if creds_source.exists():
        shutil.copy2(creds_source, creds_dest)
        os.chmod(creds_dest, 0o600)  # Set proper permissions
        print(f"✓ Kaggle credentials setup at {creds_dest}")
        return True
    else:
        print(f"❌ Credentials file not found at {creds_source}")
        return False

def create_dataset_archive():
    """Create a temporary directory with all files except the notebook"""
    source_dir = Path(__file__).parent
    temp_dir = tempfile.mkdtemp(prefix='arc2025_dataset_')
    temp_path = Path(temp_dir)
    
    print(f"Creating dataset archive in {temp_path}")
    
    # Files and directories to include
    include_patterns = [
        'main.py',
        'modules/',
        'requirements.txt',
        'setup_kaggle.py',
        'test_imports.py',
        'test_run.py',
        'test_run_simple.py',
        'test_local_run.py',
        'test_data.json',
        'README.md',
        'TEST_RESULTS.md',
        'PROJECT_DOCUMENTATION.md',
        'ARC_TECHNICAL_REFERENCE.md',
        'CONFIGURATION_GUIDE.md',
        'INTERACTION_GUIDE.md',
        'KAGGLE_SETUP_GUIDE.md',
        '.gitignore'
    ]
    
    # Files to exclude
    exclude_patterns = [
        '*.ipynb',
        '__pycache__/',
        '*.pyc',
        '*.pyo',
        '.git/',
        'kaggle_credentials.json',
        'dataset-metadata.json',
        'upload_to_kaggle.py',
        'update_dataset.py',
        '*.log',
        'submission.json',
        'test_submission*.json'
    ]
    
    copied_files = []
    
    # Copy files and directories
    for pattern in include_patterns:
        source_path = source_dir / pattern
        
        if source_path.is_file():
            dest_path = temp_path / pattern
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, dest_path)
            copied_files.append(pattern)
            print(f"  ✓ Copied file: {pattern}")
            
        elif source_path.is_dir():
            dest_path = temp_path / pattern
            shutil.copytree(source_path, dest_path, 
                          ignore=shutil.ignore_patterns(*exclude_patterns))
            copied_files.append(f"{pattern}/ (directory)")
            print(f"  ✓ Copied directory: {pattern}/")
            
            # Count files in directory
            file_count = len([f for f in dest_path.rglob('*') if f.is_file()])
            print(f"    - Contains {file_count} files")
            
            # For Kaggle CLI compatibility, also copy individual files to root
            if pattern == 'modules/':
                for module_file in dest_path.glob('*.py'):
                    root_dest = temp_path / f"modules_{module_file.name}"
                    shutil.copy2(module_file, root_dest)
                    print(f"    - Also copied as: modules_{module_file.name}")
    
    # Copy dataset metadata
    metadata_source = source_dir / 'dataset-metadata.json'
    metadata_dest = temp_path / 'dataset-metadata.json'
    shutil.copy2(metadata_source, metadata_dest)
    
    print(f"\n📦 Dataset archive created with {len(copied_files)} items:")
    for item in copied_files:
        print(f"   - {item}")
    
    return temp_path

def check_dataset_exists(dataset_id):
    """Check if dataset already exists"""
    try:
        result = subprocess.run(
            ['kaggle', 'datasets', 'list', '--user', 'jcole75', '--search', 'arc2025-solution-code'],
            capture_output=True, text=True, check=True
        )
        return 'arc2025-solution-code' in result.stdout
    except subprocess.CalledProcessError:
        return False

def create_or_update_dataset(temp_path, is_update=False):
    """Create new dataset or update existing one"""
    
    if is_update:
        print("\n🔄 Updating existing dataset...")
        cmd = ['kaggle', 'datasets', 'version', '-p', str(temp_path), '-m', 'Updated solution code']
    else:
        print("\n🆕 Creating new dataset...")
        cmd = ['kaggle', 'datasets', 'create', '-p', str(temp_path)]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("✓ Kaggle command executed successfully")
        print(f"Output: {result.stdout}")
        if result.stderr:
            print(f"Warnings: {result.stderr}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Kaggle command failed with code {e.returncode}")
        print(f"Error: {e.stderr}")
        print(f"Output: {e.stdout}")
        return False

def main():
    """Main execution function"""
    print("🚀 ARC 2025 Solution - Kaggle Dataset Uploader")
    print("=" * 60)
    
    # Setup credentials
    if not setup_kaggle_credentials():
        print("❌ Failed to setup Kaggle credentials")
        return False
    
    # Check if kaggle CLI is available
    try:
        subprocess.run(['kaggle', '--version'], capture_output=True, check=True)
        print("✓ Kaggle CLI is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kaggle CLI not found. Install with: pip install kaggle")
        return False
    
    # Create dataset archive
    temp_path = create_dataset_archive()
    
    try:
        # Check if dataset exists
        dataset_exists = check_dataset_exists('jcole75/arc2025-solution-code')
        
        if dataset_exists:
            print("\n📋 Dataset already exists, will update it")
            success = create_or_update_dataset(temp_path, is_update=True)
        else:
            print("\n📋 Dataset doesn't exist, will create it")
            success = create_or_update_dataset(temp_path, is_update=False)
        
        if success:
            print("\n🎉 SUCCESS!")
            print("Dataset available at: https://www.kaggle.com/datasets/jcole75/arc2025-solution-code")
            print("\nTo use in notebook, add this dataset as input and access files at:")
            print("  /kaggle/input/arc2025-solution-code/")
        else:
            print("\n❌ FAILED to upload dataset")
            return False
            
    finally:
        # Cleanup temp directory
        shutil.rmtree(temp_path)
        print(f"\n🧹 Cleaned up temporary directory: {temp_path}")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)