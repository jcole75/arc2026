#!/usr/bin/env python3
"""
Test script for Google Cloud Storage setup
Run this to verify GCS authentication and basic operations
"""

import os
import sys
import tempfile
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from modules.gcs_client import get_gcs_client, GCS_CONFIG
    from modules.config import GCS_CONFIG as CONFIG_GCS
    print("✅ Successfully imported GCS client module")
except ImportError as e:
    print(f"❌ Failed to import GCS client module: {e}")
    sys.exit(1)


def test_gcs_configuration():
    """Test GCS configuration setup"""
    print("\n📋 Testing GCS Configuration...")
    
    print(f"GCS Enabled: {CONFIG_GCS['enabled']}")
    print(f"Bucket Name: {CONFIG_GCS['bucket_name']}")
    print(f"Auth Method: {CONFIG_GCS['auth_method']}")
    print(f"Project ID: {CONFIG_GCS['project_id']}")
    print(f"Service Account Key: {CONFIG_GCS['service_account_key_path']}")
    
    if not CONFIG_GCS['enabled']:
        print("⚠️  GCS is disabled. Set GCS_ENABLED=true in .env to enable.")
        return False
    
    if not CONFIG_GCS['bucket_name']:
        print("❌ GCS bucket name not configured. Set GCS_BUCKET_NAME in .env")
        return False
    
    print("✅ GCS configuration looks good")
    return True


def test_gcs_client():
    """Test GCS client initialization"""
    print("\n🔗 Testing GCS Client...")
    
    client = get_gcs_client()
    
    if not client.is_available():
        print("❌ GCS client is not available")
        print("   This could be due to:")
        print("   - Missing credentials (run 'gcloud auth application-default login')")
        print("   - Incorrect bucket name or permissions")
        print("   - Invalid service account key file")
        return False
    
    print("✅ GCS client initialized successfully")
    return True


def test_gcs_operations():
    """Test basic GCS operations"""
    print("\n📁 Testing GCS Operations...")
    
    client = get_gcs_client()
    if not client.is_available():
        print("❌ GCS client not available, skipping operations test")
        return False
    
    # Test file upload/download
    try:
        # Create a temporary test file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("This is a test file for GCS operations\n")
            f.write("Created by test_gcs_setup.py\n")
            temp_file = f.name
        
        test_gcs_path = "test/gcs_test_file.txt"
        
        # Test upload
        print(f"Uploading test file to GCS: {test_gcs_path}")
        if client.upload_file(temp_file, test_gcs_path, 'results'):
            print("✅ File upload successful")
        else:
            print("❌ File upload failed")
            return False
        
        # Test file existence check
        if client.file_exists(test_gcs_path, 'results'):
            print("✅ File existence check successful")
        else:
            print("❌ File existence check failed")
            return False
        
        # Test download
        download_path = temp_file + ".downloaded"
        print(f"Downloading file from GCS to: {download_path}")
        if client.download_file(test_gcs_path, download_path, 'results'):
            print("✅ File download successful")
        else:
            print("❌ File download failed")
            return False
        
        # Verify downloaded content
        if os.path.exists(download_path):
            with open(download_path, 'r') as f:
                content = f.read()
            if "This is a test file for GCS operations" in content:
                print("✅ Downloaded file content verified")
            else:
                print("❌ Downloaded file content mismatch")
                return False
        
        # Test list files
        files = client.list_files("test/", 'results')
        if test_gcs_path.replace('test/', '') in files:
            print("✅ File listing successful")
        else:
            print("❌ File listing failed or file not found")
            return False
        
        # Clean up
        client.delete_file(test_gcs_path, 'results')
        os.unlink(temp_file)
        if os.path.exists(download_path):
            os.unlink(download_path)
        
        print("✅ All GCS operations completed successfully")
        return True
        
    except Exception as e:
        print(f"❌ GCS operations test failed: {e}")
        return False


def main():
    """Run all GCS setup tests"""
    print("🧪 Testing Google Cloud Storage Setup")
    print("=" * 50)
    
    tests = [
        ("Configuration", test_gcs_configuration),
        ("Client Initialization", test_gcs_client),
        ("Basic Operations", test_gcs_operations),
    ]
    
    passed = 0
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} test failed")
        except Exception as e:
            print(f"❌ {test_name} test error: {e}")
    
    print(f"\n📊 Test Results: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! GCS setup is working correctly.")
        return 0
    else:
        print("⚠️  Some tests failed. Check your GCS configuration and credentials.")
        return 1


if __name__ == "__main__":
    sys.exit(main())