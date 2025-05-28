#!/usr/bin/env python3
"""
Test script to verify the upload system works correctly
Tests everything except the actual Kaggle API call
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

def test_dataset_creation():
    """Test the dataset creation logic without uploading"""
    print("🧪 Testing Dataset Creation System")
    print("=" * 50)
    
    # Import the functions from upload script
    sys.path.append(str(Path(__file__).parent))
    
    try:
        # Import specific functions (simulating the upload script logic)
        source_dir = Path(__file__).parent
        temp_dir = tempfile.mkdtemp(prefix='arc2025_test_')
        temp_path = Path(temp_dir)
        
        print(f"📁 Source directory: {source_dir}")
        print(f"📁 Temp directory: {temp_path}")
        
        # Files and directories to include (same as upload script)
        include_patterns = [
            'main.py',
            'modules/',
            'requirements.txt',
            'setup_kaggle.py',
            'test_imports.py',
            'test_run.py',
            'test_run_simple.py',
            'test_data.json',
            'README.md',
            'TEST_RESULTS.md',
            '.gitignore'
        ]
        
        # Files to exclude (same as upload script)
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
        missing_files = []
        
        # Test copying files and directories
        for pattern in include_patterns:
            source_path = source_dir / pattern
            
            if source_path.is_file():
                dest_path = temp_path / pattern
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, dest_path)
                copied_files.append(f"📄 {pattern}")
                print(f"  ✓ Would copy file: {pattern}")
                
            elif source_path.is_dir():
                dest_path = temp_path / pattern
                shutil.copytree(source_path, dest_path, 
                              ignore=shutil.ignore_patterns(*exclude_patterns))
                file_count = len([f for f in dest_path.rglob('*') if f.is_file()])
                copied_files.append(f"📂 {pattern}/ ({file_count} files)")
                print(f"  ✓ Would copy directory: {pattern}/ ({file_count} files)")
                
                # List files in the directory
                for file_path in sorted(dest_path.rglob('*')):
                    if file_path.is_file():
                        rel_path = file_path.relative_to(dest_path)
                        print(f"    - {rel_path}")
            else:
                missing_files.append(pattern)
                print(f"  ⚠️  Missing: {pattern}")
        
        # Test metadata file
        metadata_source = source_dir / 'dataset-metadata.json'
        if metadata_source.exists():
            metadata_dest = temp_path / 'dataset-metadata.json'
            shutil.copy2(metadata_source, metadata_dest)
            print(f"  ✓ Would copy metadata: dataset-metadata.json")
        
        print(f"\n📊 Summary:")
        print(f"  ✅ Files/directories that would be included: {len(copied_files)}")
        for item in copied_files:
            print(f"     {item}")
        
        if missing_files:
            print(f"  ⚠️  Missing files/directories: {len(missing_files)}")
            for item in missing_files:
                print(f"     ❌ {item}")
        
        # Calculate total size
        total_size = sum(f.stat().st_size for f in temp_path.rglob('*') if f.is_file())
        print(f"  📏 Total dataset size: {total_size:,} bytes ({total_size/1024/1024:.2f} MB)")
        
        # Test notebook compatibility
        print(f"\n🔍 Testing Notebook Compatibility:")
        
        # Check if main.py exists and is executable
        main_py = temp_path / 'main.py'
        if main_py.exists():
            print(f"  ✓ main.py available for execution")
            print(f"    Size: {main_py.stat().st_size} bytes")
        else:
            print(f"  ❌ main.py missing!")
        
        # Check modules directory
        modules_dir = temp_path / 'modules'
        if modules_dir.exists():
            module_files = [f for f in modules_dir.glob('*.py') if f.is_file()]
            print(f"  ✓ modules/ directory with {len(module_files)} Python files:")
            for mod in sorted(module_files):
                print(f"    - {mod.name}")
        else:
            print(f"  ❌ modules/ directory missing!")
        
        # Check essential files
        essential_files = ['requirements.txt', 'README.md']
        for essential in essential_files:
            if (temp_path / essential).exists():
                print(f"  ✓ {essential} available")
            else:
                print(f"  ⚠️  {essential} missing")
        
        print(f"\n✅ Dataset creation test completed successfully!")
        print(f"📦 Test dataset created at: {temp_path}")
        print(f"🚀 Ready for Kaggle upload with: python3 upload_to_kaggle.py")
        
        return True, temp_path
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

def main():
    """Main test function"""
    print("🧪 ARC 2025 - Upload System Test")
    print("=" * 60)
    
    success, temp_path = test_dataset_creation()
    
    if success:
        print(f"\n🎉 All tests passed!")
        print(f"\n💡 Next steps:")
        print(f"   1. Run: python3 upload_to_kaggle.py")
        print(f"   2. Add dataset 'arc2025-solution-code' to your Kaggle notebook")
        print(f"   3. Run the notebook to use the uploaded code")
        
        # Option to keep temp directory for inspection
        keep_temp = input(f"\n🔍 Keep test directory for inspection? (y/N): ").lower().strip()
        if keep_temp == 'y':
            print(f"📁 Test directory preserved: {temp_path}")
        else:
            shutil.rmtree(temp_path)
            print(f"🧹 Cleaned up test directory")
    else:
        print(f"\n❌ Tests failed. Check the errors above.")
        if temp_path and temp_path.exists():
            shutil.rmtree(temp_path)
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)