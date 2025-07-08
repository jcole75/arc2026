#!/usr/bin/env python3
"""
Standalone script to run pre-training for ARC Prize 2025 solution
This script can be used to pre-train models before running the main solution
"""

import os
import sys
import argparse
import time
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent
src_path = project_root / 'src'
sys.path.insert(0, str(src_path))

def main():
    parser = argparse.ArgumentParser(description='Run pre-training for ARC Prize 2025 models')
    parser.add_argument('--model-path', required=True, help='Path to the base model to pre-train')
    parser.add_argument('--output-dir', required=True, help='Directory to save the pre-trained model')
    parser.add_argument('--dataset-files', nargs='+', required=True, help='Dataset files for pre-training')
    parser.add_argument('--mode', choices=['full', 'fast', 'test'], default='full', 
                       help='Pre-training mode (default: full)')
    parser.add_argument('--use-tpu', action='store_true', help='Use TPU for training (default: GPU)')
    parser.add_argument('--max-samples', type=int, help='Maximum number of samples to use')
    parser.add_argument('--batch-size', type=int, help='Training batch size per device')
    parser.add_argument('--learning-rate', type=float, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs')
    parser.add_argument('--no-augmentations', action='store_true', help='Disable data augmentations')
    
    args = parser.parse_args()
    
    # Set environment variables
    os.environ['PRETRAINING_ENABLED'] = 'True'
    os.environ['PRETRAINING_MODE'] = args.mode
    if args.use_tpu:
        os.environ['USE_TPU'] = 'True'
    
    # Import after setting environment variables
    from src.modules.config import get_pretraining_config
    from src.modules.pretraining_worker import run_pretraining_distributed
    
    print("="*70)
    print("🚀 ARC Prize 2025 - Pre-training Script")
    print("="*70)
    print(f"Model: {args.model_path}")
    print(f"Output: {args.output_dir}")
    print(f"Mode: {args.mode}")
    print(f"Device: {'TPU' if args.use_tpu else 'GPU'}")
    print(f"Dataset files: {len(args.dataset_files)}")
    
    # Validate inputs
    if not os.path.exists(args.model_path):
        print(f"❌ Error: Model path does not exist: {args.model_path}")
        return 1
    
    # Check dataset files
    existing_files = [f for f in args.dataset_files if os.path.exists(f)]
    if not existing_files:
        print(f"❌ Error: No dataset files found")
        for f in args.dataset_files:
            print(f"  Missing: {f}")
        return 1
    
    if len(existing_files) < len(args.dataset_files):
        print(f"⚠️  Warning: Only {len(existing_files)}/{len(args.dataset_files)} dataset files found")
        for f in args.dataset_files:
            if f not in existing_files:
                print(f"  Missing: {f}")
    
    # Get configuration
    config = get_pretraining_config()
    
    # Apply command line overrides
    config['datasets']['dataset_files'] = existing_files
    
    if args.max_samples:
        config['datasets']['total_max_samples'] = args.max_samples
        print(f"Max samples override: {args.max_samples}")
    
    if args.batch_size:
        if args.use_tpu:
            config['model']['tpu_training']['per_device_train_batch_size'] = args.batch_size
        else:
            config['model']['gpu_training']['per_device_train_batch_size'] = args.batch_size
        print(f"Batch size override: {args.batch_size}")
    
    if args.learning_rate:
        if args.use_tpu:
            config['model']['tpu_training']['learning_rate'] = args.learning_rate
        else:
            config['model']['gpu_training']['learning_rate'] = args.learning_rate
        print(f"Learning rate override: {args.learning_rate}")
    
    if args.epochs:
        if args.use_tpu:
            config['model']['tpu_training']['num_train_epochs'] = args.epochs
        else:
            config['model']['gpu_training']['num_train_epochs'] = args.epochs
        print(f"Epochs override: {args.epochs}")
    
    if args.no_augmentations:
        print("Disabling data augmentations")
        for key in config['augmentations']:
            if isinstance(config['augmentations'][key], (int, float)):
                config['augmentations'][key] = 0.0
            elif isinstance(config['augmentations'][key], bool):
                config['augmentations'][key] = False
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run pre-training
    print("\n" + "="*70)
    print("🚀 Starting Pre-training")
    print("="*70)
    
    start_time = time.time()
    
    try:
        success = run_pretraining_distributed(
            dataset_files=existing_files,
            model_path=args.model_path,
            output_dir=args.output_dir,
            config=config
        )
        
        duration = time.time() - start_time
        
        if success:
            print("\n" + "="*70)
            print("✅ PRE-TRAINING COMPLETED SUCCESSFULLY")
            print("="*70)
            print(f"Duration: {duration:.1f}s")
            print(f"Output: {args.output_dir}")
            
            # List output files
            if os.path.exists(args.output_dir):
                files = os.listdir(args.output_dir)
                print(f"Output files: {files}")
            
            return 0
        else:
            print("\n" + "="*70)
            print("❌ PRE-TRAINING FAILED")
            print("="*70)
            print(f"Duration: {duration:.1f}s")
            return 1
            
    except KeyboardInterrupt:
        print("\n❌ Pre-training interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pre-training failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())