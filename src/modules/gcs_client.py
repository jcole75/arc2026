"""
Google Cloud Storage client module for ARC Prize 2025 solution
Provides utilities for uploading, downloading, and managing files in GCS
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from google.cloud import storage
from google.cloud.exceptions import NotFound, GoogleCloudError
from google.auth.exceptions import DefaultCredentialsError

from .config import GCS_CONFIG

logger = logging.getLogger(__name__)


class GCSClient:
    """Google Cloud Storage client with authentication and file operations"""
    
    def __init__(self):
        """Initialize GCS client with configured authentication"""
        self.bucket_name = GCS_CONFIG['bucket_name']
        self.project_id = GCS_CONFIG['project_id']
        self.enabled = GCS_CONFIG['enabled']
        self.paths = GCS_CONFIG['paths']
        
        self._client = None
        self._bucket = None
        
        if self.enabled and self.bucket_name:
            self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the GCS client with proper authentication"""
        try:
            auth_method = GCS_CONFIG['auth_method']
            
            if auth_method == 'service_account':
                key_path = GCS_CONFIG['service_account_key_path']
                if key_path and os.path.exists(key_path):
                    self._client = storage.Client.from_service_account_json(key_path)
                    logger.info(f"GCS client initialized with service account: {key_path}")
                else:
                    raise ValueError(f"Service account key file not found: {key_path}")
                    
            elif auth_method == 'application_default':
                # Use Application Default Credentials (ADC)
                if self.project_id:
                    self._client = storage.Client(project=self.project_id)
                else:
                    self._client = storage.Client()
                logger.info("GCS client initialized with Application Default Credentials")
                
            else:
                raise ValueError(f"Unsupported auth method: {auth_method}")
            
            # Get bucket reference
            self._bucket = self._client.bucket(self.bucket_name)
            logger.info(f"Connected to GCS bucket: {self.bucket_name}")
            
        except DefaultCredentialsError as e:
            logger.error(f"GCS authentication failed: {e}")
            self.enabled = False
        except Exception as e:
            logger.error(f"Failed to initialize GCS client: {e}")
            self.enabled = False
    
    def is_available(self) -> bool:
        """Check if GCS client is available and properly initialized"""
        return self.enabled and self._client is not None and self._bucket is not None
    
    def upload_file(self, local_path: Union[str, Path], gcs_path: str, 
                   category: str = 'results', metadata: Optional[Dict] = None) -> bool:
        """
        Upload a local file to GCS
        
        Args:
            local_path: Path to local file
            gcs_path: Path within the bucket (without category prefix)
            category: Category for organizing files ('models', 'datasets', 'results', etc.)
            metadata: Optional metadata to attach to the file
            
        Returns:
            True if upload successful, False otherwise
        """
        if not self.is_available():
            logger.warning("GCS client not available, skipping upload")
            return False
        
        try:
            local_path = Path(local_path)
            if not local_path.exists():
                logger.error(f"Local file does not exist: {local_path}")
                return False
            
            # Construct full GCS path
            full_gcs_path = f"{self.paths.get(category, '')}{gcs_path}"
            blob = self._bucket.blob(full_gcs_path)
            
            # Set metadata if provided
            if metadata:
                blob.metadata = metadata
            
            # Upload with retry logic
            for attempt in range(GCS_CONFIG['max_retries']):
                try:
                    blob.upload_from_filename(
                        str(local_path),
                        chunk_size=GCS_CONFIG['chunk_size'],
                        timeout=GCS_CONFIG['timeout']
                    )
                    logger.info(f"Uploaded {local_path} to gs://{self.bucket_name}/{full_gcs_path}")
                    return True
                    
                except Exception as e:
                    if attempt < GCS_CONFIG['max_retries'] - 1:
                        logger.warning(f"Upload attempt {attempt + 1} failed, retrying: {e}")
                        continue
                    else:
                        raise
            
        except Exception as e:
            logger.error(f"Failed to upload {local_path} to GCS: {e}")
            return False
    
    def download_file(self, gcs_path: str, local_path: Union[str, Path], 
                     category: str = 'results') -> bool:
        """
        Download a file from GCS to local storage
        
        Args:
            gcs_path: Path within the bucket (without category prefix)
            local_path: Local destination path
            category: Category for organizing files
            
        Returns:
            True if download successful, False otherwise
        """
        if not self.is_available():
            logger.warning("GCS client not available, skipping download")
            return False
        
        try:
            local_path = Path(local_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Construct full GCS path
            full_gcs_path = f"{self.paths.get(category, '')}{gcs_path}"
            blob = self._bucket.blob(full_gcs_path)
            
            # Check if blob exists
            if not blob.exists():
                logger.error(f"File does not exist in GCS: gs://{self.bucket_name}/{full_gcs_path}")
                return False
            
            # Download with retry logic
            for attempt in range(GCS_CONFIG['max_retries']):
                try:
                    blob.download_to_filename(
                        str(local_path),
                        timeout=GCS_CONFIG['timeout']
                    )
                    logger.info(f"Downloaded gs://{self.bucket_name}/{full_gcs_path} to {local_path}")
                    return True
                    
                except Exception as e:
                    if attempt < GCS_CONFIG['max_retries'] - 1:
                        logger.warning(f"Download attempt {attempt + 1} failed, retrying: {e}")
                        continue
                    else:
                        raise
            
        except Exception as e:
            logger.error(f"Failed to download {gcs_path} from GCS: {e}")
            return False
    
    def upload_directory(self, local_dir: Union[str, Path], gcs_prefix: str, 
                        category: str = 'results', exclude_patterns: Optional[List[str]] = None) -> int:
        """
        Upload a directory recursively to GCS
        
        Args:
            local_dir: Local directory to upload
            gcs_prefix: GCS path prefix for uploaded files
            category: Category for organizing files
            exclude_patterns: List of glob patterns to exclude
            
        Returns:
            Number of files successfully uploaded
        """
        if not self.is_available():
            logger.warning("GCS client not available, skipping directory upload")
            return 0
        
        local_dir = Path(local_dir)
        if not local_dir.exists() or not local_dir.is_dir():
            logger.error(f"Local directory does not exist: {local_dir}")
            return 0
        
        uploaded_count = 0
        exclude_patterns = exclude_patterns or []
        
        for file_path in local_dir.rglob('*'):
            if file_path.is_file():
                # Check exclusion patterns
                should_exclude = False
                for pattern in exclude_patterns:
                    if file_path.match(pattern):
                        should_exclude = True
                        break
                
                if should_exclude:
                    continue
                
                # Calculate relative path and GCS path
                relative_path = file_path.relative_to(local_dir)
                gcs_path = f"{gcs_prefix}/{relative_path}".replace('\\', '/')
                
                if self.upload_file(file_path, gcs_path, category):
                    uploaded_count += 1
        
        logger.info(f"Uploaded {uploaded_count} files from {local_dir} to GCS")
        return uploaded_count
    
    def list_files(self, prefix: str = "", category: str = 'results') -> List[str]:
        """
        List files in GCS with given prefix
        
        Args:
            prefix: File prefix to filter by
            category: Category to list files from
            
        Returns:
            List of file paths in GCS
        """
        if not self.is_available():
            logger.warning("GCS client not available, cannot list files")
            return []
        
        try:
            full_prefix = f"{self.paths.get(category, '')}{prefix}"
            blobs = self._bucket.list_blobs(prefix=full_prefix)
            
            file_paths = []
            for blob in blobs:
                # Remove category prefix from the path
                path = blob.name
                if path.startswith(self.paths.get(category, '')):
                    path = path[len(self.paths.get(category, '')):]
                file_paths.append(path)
            
            return file_paths
            
        except Exception as e:
            logger.error(f"Failed to list files from GCS: {e}")
            return []
    
    def delete_file(self, gcs_path: str, category: str = 'results') -> bool:
        """
        Delete a file from GCS
        
        Args:
            gcs_path: Path within the bucket (without category prefix)
            category: Category of the file
            
        Returns:
            True if deletion successful, False otherwise
        """
        if not self.is_available():
            logger.warning("GCS client not available, skipping deletion")
            return False
        
        try:
            full_gcs_path = f"{self.paths.get(category, '')}{gcs_path}"
            blob = self._bucket.blob(full_gcs_path)
            
            if blob.exists():
                blob.delete()
                logger.info(f"Deleted gs://{self.bucket_name}/{full_gcs_path}")
                return True
            else:
                logger.warning(f"File does not exist in GCS: gs://{self.bucket_name}/{full_gcs_path}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to delete {gcs_path} from GCS: {e}")
            return False
    
    def file_exists(self, gcs_path: str, category: str = 'results') -> bool:
        """
        Check if a file exists in GCS
        
        Args:
            gcs_path: Path within the bucket (without category prefix)
            category: Category of the file
            
        Returns:
            True if file exists, False otherwise
        """
        if not self.is_available():
            return False
        
        try:
            full_gcs_path = f"{self.paths.get(category, '')}{gcs_path}"
            blob = self._bucket.blob(full_gcs_path)
            return blob.exists()
            
        except Exception as e:
            logger.error(f"Failed to check file existence in GCS: {e}")
            return False


# Global GCS client instance
gcs_client = GCSClient()


def get_gcs_client() -> GCSClient:
    """Get the global GCS client instance"""
    return gcs_client


# Convenience functions for common operations
def upload_to_gcs(local_path: Union[str, Path], gcs_path: str, 
                  category: str = 'results', metadata: Optional[Dict] = None) -> bool:
    """Convenience function to upload a file to GCS"""
    return gcs_client.upload_file(local_path, gcs_path, category, metadata)


def download_from_gcs(gcs_path: str, local_path: Union[str, Path], 
                      category: str = 'results') -> bool:
    """Convenience function to download a file from GCS"""
    return gcs_client.download_file(gcs_path, local_path, category)


def upload_results(local_path: Union[str, Path], gcs_path: str, 
                   metadata: Optional[Dict] = None) -> bool:
    """Convenience function to upload results to GCS"""
    return upload_to_gcs(local_path, gcs_path, 'results', metadata)


def upload_model(local_path: Union[str, Path], gcs_path: str, 
                 metadata: Optional[Dict] = None) -> bool:
    """Convenience function to upload a model to GCS"""
    return upload_to_gcs(local_path, gcs_path, 'models', metadata)