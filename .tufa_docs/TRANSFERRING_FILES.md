# Transferring Files to Network Volumes

Quick guide for getting models, datasets, and other files into your SkyPilot cluster's NFS volumes.

## Method 1: Google Cloud Storage (GCS) - Recommended

### Setup Authentication

Add to your `dev_simple.yaml` setup section:

```bash
# Install GCS tools
pip install google-cloud-storage

# Option A: Service Account Key
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json

# Option B: For public buckets (no auth needed)
# Just use gsutil commands directly
```

### Download Files During Setup

```yaml
setup: |
  # ... existing setup ...
  
  # Create directories
  mkdir -p /mnt/builds/models /mnt/builds/arc-data
  
  # Download models (with parallel transfers)
  gsutil -m cp -r gs://your-bucket/models/codet5-small /mnt/builds/models/
  
  # Download datasets
  gsutil cp gs://your-bucket/datasets/arc_challenges.json /mnt/builds/arc-data/
  
  # For large files, use optimized settings
  gsutil -m -o "GSUtil:parallel_thread_count=8" cp -r gs://your-bucket/large-model /mnt/builds/models/
```

### Download from Running Instance

```bash
# SSH into your instance
sky status jack-arc-dev
ssh jack-arc-dev

# Download files directly
gsutil -m cp -r gs://your-bucket/models/* /mnt/builds/models/
gsutil cp gs://your-bucket/data/challenges.json /mnt/builds/arc-data/

# Resume interrupted transfers
gsutil -m cp -r -n gs://your-bucket/models/* /mnt/builds/models/
```

### Benefits
- **Fast**: Optimized for cloud-to-cloud transfers
- **Parallel**: Multiple files simultaneously with `-m` flag
- **Resumable**: Handles network interruptions
- **Persistent**: Files stay on NFS for all instances

## Method 2: SCP - For Local/Custom Files

### Copy from Local Machine

```bash
# Launch your dev instance first
sky launch -c arc-dev dev_simple.yaml

# Copy files from local machine
scp -r ~/local-models/ arc-dev:/mnt/builds/models/
scp ~/datasets/arc_data.json arc-dev:/mnt/builds/arc-data/

# For large files, use rsync for resumability
rsync -avz --progress ~/large-model/ arc-dev:/mnt/builds/models/large-model/
```

### Copy from Another Server

```bash
# SSH into your instance
sky ssh arc-dev

# Copy from another server
scp -r user@other-server:/path/to/models/* /mnt/builds/models/
rsync -avz user@other-server:/datasets/ /mnt/builds/arc-data/
```

### Copy Between Instances

```bash
# Copy from one SkyPilot instance to another
scp -r source-instance:/mnt/builds/models/trained-model target-instance:/mnt/builds/models/
```

### Benefits
- **Simple**: Standard SSH-based transfer
- **Flexible**: Works with any SSH-accessible source
- **Secure**: Uses SSH encryption
- **Familiar**: Standard Unix tools

## File Organization

Organize your NFS files consistently:

```
/mnt/builds/
├── models/
│   ├── codet5-small/
│   ├── codet5-large/
│   └── custom-model/
├── arc-data/
│   ├── test_challenges.json
│   ├── eval_challenges.json
│   └── training_challenges.json
└── resources/
    └── other-files/
```

## Using the Files

Update your configuration to use the transferred files:

```python
# In src/modules/config.py
elif IS_SKYPILOT:
    MODEL_PATHS = [
        '/mnt/builds/models/codet5-small',
        '/mnt/builds/models/codet5-large',
    ]

def get_data_path():
    if IS_SKYPILOT:
        return '/mnt/builds/arc-data/test_challenges.json'
    # ...
```

## Performance Tips

### GCS Optimization
```bash
# More parallel threads for large transfers
gsutil -m -o "GSUtil:parallel_thread_count=16" cp -r gs://bucket/* /mnt/builds/

# Sliced downloads for very large files
gsutil -o "GSUtil:sliced_object_download_max_components=8" cp gs://bucket/huge-file /mnt/builds/
```

### SCP/Rsync Optimization
```bash
# Compress transfers for slower networks
scp -C -r ~/models/ arc-dev:/mnt/builds/models/

# Resume interrupted rsync transfers
rsync -avz --partial --progress ~/data/ arc-dev:/mnt/builds/arc-data/

# Parallel rsync for multiple files
find ~/models -name "*.bin" | parallel -j4 rsync -avz {} arc-dev:/mnt/builds/models/
```

## Quick Commands

```bash
# GCS: Download all models
gsutil -m cp -r gs://my-bucket/models/* /mnt/builds/models/

# SCP: Copy local dataset
scp ~/arc_data.json arc-dev:/mnt/builds/arc-data/

# Check what's available
ls -la /mnt/builds/models/
du -sh /mnt/builds/*
```

## When to Use Which

- **GCS**: Large files, cloud-stored assets, automated setups
- **SCP**: Local files, one-off transfers, custom datasets

Both methods put files in the shared NFS storage, so they're available to all your instances and persist between sessions.

## From Kaggle
If you're using Kaggle datasets, you can download them directly to your SkyPilot instance:

```bash
# SSH into your instance
sky status jack-arc-dev
ssh jack-arc-dev
# Set up Kaggle API using environment variables
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key
# Download dataset
kaggle datasets download -d your-dataset-name -p /mnt/builds/arc-data/
# Unzip if needed
unzip /mnt/builds/arc-data/your-dataset-name.zip -d /mnt/builds/arc-data/
```