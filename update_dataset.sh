#!/bin/bash
# Quick update script for ongoing development
# Usage: ./update_dataset.sh [commit_message]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Default commit message
COMMIT_MSG="${1:-Updated solution code}"

echo "ARC Prize 2026 - Quick Dataset Update"
echo "====================================="

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found"
    exit 1
fi

# Check if kaggle CLI is available
if ! command -v kaggle &> /dev/null; then
    echo "❌ Kaggle CLI not found. Install with: pip install kaggle"
    exit 1
fi

echo "Version note: $COMMIT_MSG"

# Run the upload script
echo "Uploading to Kaggle..."
python3 scripts/upload_to_kaggle.py --version-note "$COMMIT_MSG"

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Dataset updated successfully"
    echo "🔗 View at: https://www.kaggle.com/datasets/jcole75/arc2026-solution-code"
    echo ""
    echo "To use in a notebook:"
    echo "  1. Add 'arc2026-solution-code' as an input dataset"
    echo "  2. Files will be available at /kaggle/input/arc2026-solution-code/"
else
    echo "❌ Upload failed"
    exit 1
fi
