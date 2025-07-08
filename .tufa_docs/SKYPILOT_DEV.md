# SkyPilot Dev Environment - Simple Setup

Basic SkyPilot development environment for the ARC Prize 2025 solution.

## Quick Start

```bash
# Launch dev instance
sky launch -c arc-dev dev_simple.yaml

# SSH into instance
sky ssh arc-dev

# Run the solution
cd /workspace/arc2025solution
python -m src.main
```

## What This Sets Up

### Environment Detection
- Automatically detects SkyPilot environment via `SKYPILOT_TASK_ID`
- Sets up basic NFS paths for persistence

### Storage Locations
```bash
/mnt/checkpoints/arc-dev-{TASK_ID}/  # For model weights, cached data
/mnt/logs/arc-dev-{TASK_ID}/         # For execution logs  
/mnt/artifacts/arc-dev-{TASK_ID}/    # For results (submission.json)
/mnt/builds/                         # Read-only shared resources
```

### What You Need to Configure Manually

1. **Models**: Set your model paths in config or via environment
2. **Data**: Place ARC data where you want it  
3. **Batch sizes**: Adjust in model settings as needed
4. **Performance settings**: Tune for your specific needs

## Environment Variables

The solution will automatically set these in SkyPilot:
```bash
CHECKPOINTS_DIR="/mnt/checkpoints/arc-dev-{TASK_ID}/"
LOGS_DIR="/mnt/logs/arc-dev-{TASK_ID}/"  
ARTIFACTS_DIR="/mnt/artifacts/arc-dev-{TASK_ID}/"
```

## Customization

Edit `.env` file or config directly:
```bash
USE_TPU=false
TEST_MODE=true  # For faster iteration
DEBUG_MODE=true
```

## Cleanup

```bash
# Terminate instance when done
sky down arc-dev
```

That's it! Simple and straightforward for development work.