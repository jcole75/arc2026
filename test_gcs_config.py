#!/usr/bin/env python3
"""
Test script for Google Cloud Storage configuration (without requiring google-cloud-storage)
Run this to verify GCS configuration setup
"""

import os
import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from modules.config import GCS_CONFIG
    print("✅ Successfully imported GCS configuration")
except ImportError as e:
    print(f"❌ Failed to import GCS configuration: {e}")
    sys.exit(1)


def test_gcs_configuration():
    """Test GCS configuration setup"""
    print("\n📋 Testing GCS Configuration...")
    
    print(f"GCS Enabled: {GCS_CONFIG['enabled']}")
    print(f"Bucket Name: {GCS_CONFIG['bucket_name']}")
    print(f"Auth Method: {GCS_CONFIG['auth_method']}")
    print(f"Project ID: {GCS_CONFIG['project_id']}")
    print(f"Service Account Key: {GCS_CONFIG['service_account_key_path']}")
    print(f"Paths: {GCS_CONFIG['paths']}")
    print(f"Chunk Size: {GCS_CONFIG['chunk_size']}")
    print(f"Timeout: {GCS_CONFIG['timeout']}")
    print(f"Max Retries: {GCS_CONFIG['max_retries']}")
    
    # Validate required configuration
    issues = []
    
    if GCS_CONFIG['enabled'] and not GCS_CONFIG['bucket_name']:
        issues.append("GCS is enabled but bucket name is not set (GCS_BUCKET_NAME)")
    
    if GCS_CONFIG['auth_method'] == 'service_account' and not GCS_CONFIG['service_account_key_path']:
        issues.append("Service account auth method selected but key path not set (GCS_SERVICE_ACCOUNT_KEY_PATH)")
    
    if GCS_CONFIG['auth_method'] not in ['service_account', 'application_default']:
        issues.append(f"Invalid auth method: {GCS_CONFIG['auth_method']}")
    
    if issues:
        print("\n❌ Configuration Issues:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    
    if not GCS_CONFIG['enabled']:
        print("⚠️  GCS is disabled. To enable:")
        print("   1. Copy .env.example to .env")
        print("   2. Set GCS_ENABLED=true")
        print("   3. Configure GCS_BUCKET_NAME and other settings")
        return True  # Not an error, just disabled
    
    print("✅ GCS configuration is valid")
    return True


def test_env_file():
    """Test .env file configuration"""
    print("\n📄 Checking Environment File...")
    
    project_root = Path(__file__).parent
    env_file = project_root / '.env'
    env_example = project_root / '.env.example'
    
    if env_example.exists():
        print("✅ .env.example file exists")
    else:
        print("❌ .env.example file missing")
        return False
    
    if env_file.exists():
        print("✅ .env file exists")
        print("   Configuration will be loaded from .env file")
    else:
        print("⚠️  .env file not found")
        print("   To configure GCS:")
        print("   1. cp .env.example .env")
        print("   2. Edit .env with your GCS settings")
        print("   3. Set GCS_ENABLED=true to enable GCS")
    
    return True


def show_setup_instructions():
    """Show setup instructions for GCS"""
    print("\n📚 Google Cloud Storage Setup Instructions")
    print("=" * 50)
    
    print("\n1. Install the Google Cloud Storage library:")
    print("   pip install google-cloud-storage>=2.10.0")
    
    print("\n2. Set up authentication (choose one method):")
    
    print("\n   Method A: Application Default Credentials (Recommended)")
    print("   - Install Google Cloud CLI: https://cloud.google.com/sdk/docs/install")
    print("   - Run: gcloud auth application-default login")
    print("   - Set GCS_AUTH_METHOD=application_default in .env")
    
    print("\n   Method B: Service Account Key File")
    print("   - Download service account key JSON from Google Cloud Console")
    print("   - Set GCS_AUTH_METHOD=service_account in .env")
    print("   - Set GCS_SERVICE_ACCOUNT_KEY_PATH=/path/to/key.json in .env")
    
    print("\n3. Configure your bucket and project:")
    print("   - Create a GCS bucket in Google Cloud Console")
    print("   - Set GCS_BUCKET_NAME=your-bucket-name in .env")
    print("   - Set GCS_PROJECT_ID=your-project-id in .env")
    
    print("\n4. Enable GCS integration:")
    print("   - Set GCS_ENABLED=true in .env")
    
    print("\n5. Test the setup:")
    print("   - Run: python3 test_gcs_setup.py")


def main():
    """Run configuration tests and show setup instructions"""
    print("🧪 Testing Google Cloud Storage Configuration")
    print("=" * 50)
    
    tests = [
        ("Environment File", test_env_file),
        ("GCS Configuration", test_gcs_configuration),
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
    
    print(f"\n📊 Configuration Test Results: {passed}/{len(tests)} tests passed")
    
    if not GCS_CONFIG['enabled']:
        show_setup_instructions()
    elif passed == len(tests):
        print("\n🎉 Configuration tests passed!")
        print("Next steps:")
        print("1. Install google-cloud-storage: pip install google-cloud-storage>=2.10.0")
        print("2. Set up authentication as shown above")
        print("3. Run: python3 test_gcs_setup.py to test full functionality")
    else:
        print("\n⚠️  Some configuration tests failed. Check your .env file.")
        show_setup_instructions()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())