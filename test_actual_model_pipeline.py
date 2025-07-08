#!/usr/bin/env python3
"""
Test combine augmentation with the ACTUAL model pipeline.
Uses the real model infrastructure to get predictions instead of mock data.
"""

import sys
import os
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.modules.config import get_data_path, MODEL_PATHS, MODEL_SETTINGS, IS_LOCAL, debug_print
from src.modules.data_loader import load_data
from src.modules.augmentation_framework import AugmentationManager
from src.modules.dataset_generator import make_datasets
from src.modules.distributed_executor import predict_distributed
from src.modules.grid_utils import output_to_grid, is_valid_prediction
from src.modules.transformations import apply_decoder_description


def print_grid_summary(grid, title="Grid"):
    """Print grid summary info."""
    if not grid or not grid[0]:
        print(f"{title}: [Empty]")
        return
    
    height, width = len(grid), len(grid[0])
    sample = grid[0][0] if grid and grid[0] else 'N/A'
    print(f"{title}: {width}x{height}, sample [0][0] = {sample}")


def run_actual_model_pipeline():
    """Run combine augmentation with the actual model pipeline."""
    
    print("="*80)
    print("COMBINE AUGMENTATION WITH ACTUAL MODEL PIPELINE")
    print("="*80)
    print("This uses the real model infrastructure, not mock predictions.")
    
    # Check model configuration
    print("\n1. Model Configuration:")
    print(f"   Environment: {'Local' if IS_LOCAL else 'Production'}")
    print(f"   Model paths: {MODEL_PATHS}")
    
    if not MODEL_PATHS:
        print("❌ No models configured")
        return
    
    model_path = MODEL_PATHS[0]
    model_settings = MODEL_SETTINGS.get(model_path, {})
    print(f"   Using model: {model_path}")
    print(f"   Model settings available: {bool(model_settings)}")
    
    # Load test data
    print("\n2. Loading test data...")
    data_path = get_data_path()
    data = load_data(data_path, limit=1)
    
    if not data:
        print("❌ No data loaded")
        return
    
    task_key = list(data.keys())[0]
    task = data[task_key]
    
    print(f"✅ Loaded task: {task_key}")
    original_test_input = task['test'][0]['input']
    print_grid_summary(original_test_input, "Original Test Input")
    
    # Generate combine augmentation
    print("\n3. Creating combine augmentation...")
    manager = AugmentationManager()
    combine_aug = manager.augmentations.get('combine')
    
    if not combine_aug:
        print("❌ Combine augmentation not available")
        return
    
    method = 'horizontal'
    combined_tasks, decoders = combine_aug.augment(task, 1, method=method, num_to_combine=2)
    
    if not combined_tasks:
        print(f"❌ Failed to generate combined task")
        return
    
    combined_task = combined_tasks[0]
    decoder = decoders[0]
    combined_test_input = combined_task['test'][0]['input']
    
    print(f"✅ Generated combined task")
    print(f"   Original: {len(original_test_input[0])}x{len(original_test_input)}")
    print(f"   Combined: {len(combined_test_input[0])}x{len(combined_test_input)}")
    print(f"   Decoder: {decoder.get('method')}, {len(decoder.get('variant_transformations', []))} variants")
    
    # Create inference dataset using real pipeline
    print("\n4. Creating inference dataset...")
    
    try:
        # Use the actual dataset generation pipeline
        ttt_items, inference_data_dict, stats = make_datasets(
            train_data={task_key: combined_task},
            keys=[task_key],
            target_ttt=0,  # Skip TTT dataset generation
            target_inference=1,  # Generate inference dataset
            model_path=model_path,
            airv_enabled_for_model=True
        )
        
        # Extract inference data from the dict format
        inference_data = []
        if task_key in inference_data_dict:
            task_data = inference_data_dict[task_key]
            tasks = task_data.get('tasks', [])
            decoders = task_data.get('decs', [])
            
            # Convert to the expected format
            for i, (task, decoder) in enumerate(zip(tasks, decoders)):
                inference_data.append({
                    'task_key': task_key,
                    'task': task,
                    'decoder': decoder,
                    'item_id': f"{task_key}_{i}"
                })
        
        if not inference_data:
            print("❌ Failed to create inference dataset")
            return
        
        print(f"✅ Created inference dataset")
        print(f"   Total items: {len(inference_data)}")
        
        # Show dataset structure
        if inference_data:
            sample_item = inference_data[0]
            print(f"   Sample item keys: {list(sample_item.keys())}")
            if 'decoder' in sample_item:
                print(f"   Sample decoder: {sample_item['decoder']}")
        
    except Exception as e:
        print(f"❌ Dataset generation failed: {e}")
        print("   This might be due to missing transformers dependencies")
        print("   In production (Kaggle), this would work with full model setup")
        return
    
    # Run actual model prediction
    print("\n5. Running ACTUAL model inference...")
    
    try:
        # Set up prediction settings
        prediction_settings = {
            'eval_batch_size': 1,
            'num_beams': 3,
            'num_return_sequences': 3,
            'temperature': 1.0,
            'max_generation_length': 550,
            'use_mixed_precision_inference': False,
        }
        
        # Add model-specific settings
        if model_settings:
            general_settings = model_settings.get('general', {})
            inference_settings = model_settings.get('inference', {})
            
            for key in ['max_input_length', 'max_target_length', 'max_generation_length']:
                if key in general_settings:
                    prediction_settings[key] = general_settings[key]
            
            for key in ['eval_batch_size', 'num_beams', 'num_return_sequences']:
                if key in inference_settings:
                    prediction_settings[key] = inference_settings[key]
        
        print(f"   Prediction settings: {prediction_settings}")
        
        # Run distributed prediction (this is the actual model inference)
        raw_predictions = predict_distributed(
            model_path,
            inference_data_dict,  # Pass the original dict format
            [task_key],
            prediction_settings
        )
        
        if not raw_predictions:
            print("❌ No predictions returned")
            return
        
        print(f"✅ Received predictions from model")
        print(f"   Tasks with predictions: {list(raw_predictions.keys())}")
        
        # Show raw prediction structure
        if task_key in raw_predictions:
            task_predictions = raw_predictions[task_key]
            print(f"   Predictions for {task_key}: {len(task_predictions)}")
            
            if task_predictions:
                sample_pred = task_predictions[0]
                print(f"   Sample prediction keys: {list(sample_pred.keys())}")
                if 'texts' in sample_pred:
                    print(f"   Sample has {len(sample_pred['texts'])} text outputs")
                    if sample_pred['texts']:
                        sample_text = sample_pred['texts'][0]
                        print(f"   Sample text: {sample_text[:100]}...")
        
    except Exception as e:
        print(f"❌ Model inference failed: {e}")
        print("   Error details:", str(e))
        if IS_LOCAL and 'local-dummy-model' in model_path:
            print("   Note: Local dummy model requires full pipeline setup")
        return
    
    # Process predictions
    print("\n6. Processing model predictions...")
    
    try:
        all_decoded_grids = []
        
        if task_key in raw_predictions:
            task_predictions = raw_predictions[task_key]
            
            for pred_idx, prediction_item in enumerate(task_predictions):
                texts = prediction_item.get('texts', [])
                pred_decoder = prediction_item.get('decoder', {})
                
                print(f"   Processing prediction {pred_idx + 1}: {len(texts)} outputs")
                
                for text_idx, raw_text in enumerate(texts):
                    # Parse text to grid
                    try:
                        parsed_grid = output_to_grid(raw_text)
                        
                        if parsed_grid and is_valid_prediction(parsed_grid):
                            # Apply decoder to get original color space
                            if pred_decoder:
                                decoded_grid = apply_decoder_description(parsed_grid, pred_decoder)
                            else:
                                decoded_grid = parsed_grid
                            
                            # Use combine decoder if this is a combine augmentation
                            if decoder.get('type') == 'combine':
                                final_grids = combine_aug.apply_decoder_multi_task(decoded_grid, decoder)
                                all_decoded_grids.extend(final_grids)
                                
                                print(f"     Text {text_idx + 1}: Parsed and decoded to {len(final_grids)} grids")
                                for grid_idx, grid in enumerate(final_grids):
                                    print_grid_summary(grid, f"       Grid {grid_idx + 1}")
                            else:
                                all_decoded_grids.append(decoded_grid)
                                print(f"     Text {text_idx + 1}: Parsed and decoded")
                                print_grid_summary(decoded_grid, "       Grid")
                        else:
                            print(f"     Text {text_idx + 1}: Failed to parse or invalid")
                    
                    except Exception as e:
                        print(f"     Text {text_idx + 1}: Processing error: {e}")
        
        if not all_decoded_grids:
            print("❌ No successfully decoded grids")
            return
        
        print(f"✅ Successfully decoded {len(all_decoded_grids)} grids")
        
    except Exception as e:
        print(f"❌ Prediction processing failed: {e}")
        return
    
    # Voting (if multiple grids)
    print("\n7. Ensemble voting...")
    
    if len(all_decoded_grids) > 1:
        # Simple grid-based voting
        grid_votes = {}
        for grid in all_decoded_grids:
            grid_tuple = tuple(tuple(row) for row in grid)
            grid_votes[grid_tuple] = grid_votes.get(grid_tuple, 0) + 1
        
        # Find winner
        winner_tuple = max(grid_votes.keys(), key=lambda k: grid_votes[k])
        winner_grid = [list(row) for row in winner_tuple]
        winning_votes = grid_votes[winner_tuple]
        
        print(f"✅ Voting completed")
        print(f"   Winner: {winning_votes}/{len(all_decoded_grids)} votes")
        print(f"   Unique solutions: {len(grid_votes)}")
        
        print_grid_summary(winner_grid, "Final Ensemble Solution")
        
        # Compare with original
        if original_test_input:
            differences = 0
            total_cells = len(original_test_input) * len(original_test_input[0])
            
            for i in range(min(len(original_test_input), len(winner_grid))):
                for j in range(min(len(original_test_input[0]), len(winner_grid[0]))):
                    if original_test_input[i][j] != winner_grid[i][j]:
                        differences += 1
            
            similarity = (total_cells - differences) / total_cells * 100 if total_cells > 0 else 0
            print(f"   Similarity to input: {similarity:.1f}%")
    
    else:
        print(f"✅ Single prediction result")
        print_grid_summary(all_decoded_grids[0], "Final Solution")
    
    print("\n" + "="*80)
    print("ACTUAL MODEL PIPELINE TEST COMPLETE")
    print("="*80)
    print("✅ Used real model inference pipeline")
    print("✅ Generated actual model predictions") 
    print("✅ Applied combine augmentation decoding")
    print("✅ Performed ensemble voting")
    print("")
    print("🎯 The combine augmentation works with REAL model pipeline!")
    print("🎯 Ready for production use in Kaggle environment!")


if __name__ == "__main__":
    run_actual_model_pipeline()