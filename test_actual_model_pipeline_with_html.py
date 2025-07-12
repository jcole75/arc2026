#!/usr/bin/env python3
"""
Test combine augmentation with the ACTUAL model pipeline and generate HTML report.
Uses the real model infrastructure to get predictions and creates visualization like test_combine_augmentation_visualization.py
"""

import sys
import os
import argparse
from pathlib import Path
import json
import base64
from io import BytesIO
import ast
from collections import Counter

# Add src to path
# Use absolute path to avoid issues with current working directory
script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(script_dir.parent))


from src.modules.config import get_data_path, MODEL_PATHS, MODEL_SETTINGS, IS_LOCAL, debug_print
from src.modules.data_loader import load_data
from src.modules.augmentation_framework import AugmentationManager
from src.modules.dataset_generator import make_datasets
from src.modules.distributed_executor import predict_distributed
from src.modules.grid_utils import output_to_grid, is_valid_prediction, makeprompt, is_grid
from src.modules.transformations import apply_decoder_description

# Try to import visualization tools
try:
    from src.modules.visuals import plot_riddle_two_rows
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("⚠️  Visualization libraries not available - will generate text-based report")


def create_grid_visualization(grid, title="Grid"):
    """Create a base64 encoded visualization of a single grid."""
    if not VISUALIZATION_AVAILABLE:
        return None
        
    if not grid or not grid[0]:
        # print(f"Warning: Empty grid provided for visualization: {title}")
        return None
    
    try:
        # Dynamic figure sizing
        height, width = len(grid), len(grid[0])
        fig_width = max(6, width * 0.4)
        fig_height = max(6, height * 0.4)
        fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height))
        
        # Create the grid visualization
        arc_colors = ['#000000', '#0074D9', '#FF4136', '#2ECC40', '#FFDC00', 
                      '#AAAAAA', '#F012BE', '#FF851B', '#7FDBFF', '#870C25']
        
        for i in range(height):
            for j in range(width):
                try:
                    color_idx = int(grid[i][j]) % 10
                    ax.add_patch(plt.Rectangle((j, height-1-i), 1, 1, 
                                               facecolor=arc_colors[color_idx], 
                                               edgecolor='black', linewidth=0.5))
                except (ValueError, IndexError) as e:
                    # print(f"Warning: Invalid cell value at [{i}][{j}]: {grid[i][j]} in {title}")
                    # Use black color for invalid values
                    ax.add_patch(plt.Rectangle((j, height-1-i), 1, 1, 
                                               facecolor='#000000', 
                                               edgecolor='black', linewidth=0.5))
        
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Convert to base64
        buffer = BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=72)
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close(fig)
        
        # print(f"✓ Created visualization for {title} ({width}x{height})")
        return img_base64
    except Exception as e:
        print(f"Failed to create grid visualization for {title}: {e}")
        import traceback
        traceback.print_exc()
        return None


def print_grid_summary(grid, title="Grid"):
    """Print grid summary info."""
    if not grid or not grid[0]:
        print(f"{title}: [Empty]")
        return
    
    height, width = len(grid), len(grid[0])
    sample = grid[0][0] if grid and grid[0] else 'N/A'
    print(f"{title}: {width}x{height}, sample [0][0] = {sample}")


def run_actual_model_pipeline_with_visualization(task_key, task, output_dir):
    """Run combine augmentation with the actual model pipeline and collect results for visualization."""
    
    print(f"\n=== Testing Actual Model Pipeline on {task_key} ===")
    
    # Results to collect for HTML generation
    result = {
        'task_id': task_key,
        'original_task': task,
        'success': False,
        'error': None,
        'model_info': {},
        'augmentation_info': {},
        'predictions': [],
        'raw_output_grids': [], # To store the large grids from the model
        'decoded_grids': [],
        'grid_details': [],
        'voting_results': {},
        'steps': []
    }
    
    # Check model configuration
    print("\n1. Model Configuration:")
    print(f"   Environment: {'Local' if IS_LOCAL else 'Production'}")
    print(f"   Model paths: {MODEL_PATHS}")
    
    if not MODEL_PATHS:
        error_msg = "No models configured"
        print(f"❌ {error_msg}")
        result['error'] = error_msg
        return result
    
    model_path = MODEL_PATHS[0]
    model_settings = MODEL_SETTINGS.get(model_path, {})
    print(f"   Using model: {model_path}")
    print(f"   Model settings available: {bool(model_settings)}")
    
    result['model_info'] = {
        'path': model_path,
        'is_local': IS_LOCAL,
        'settings_available': bool(model_settings)
    }
    result['steps'].append("✅ Model configuration loaded")
    
    original_test_input = task['test'][0]['input']
    print_grid_summary(original_test_input, "Original Test Input")
    
    # Generate combine augmentation
    print("\n2. Creating combine augmentation...")
    manager = AugmentationManager()
    combine_aug = manager.augmentations.get('combine')
    
    if not combine_aug:
        error_msg = "Combine augmentation not available"
        print(f"❌ {error_msg}")
        result['error'] = error_msg
        return result
    
    method = 'horizontal'
    combined_tasks, decoders = combine_aug.augment(task, 1, method=method, num_to_combine=2)
    
    if not combined_tasks:
        error_msg = "Failed to generate combined task"
        print(f"❌ {error_msg}")
        result['error'] = error_msg
        return result
    
    combined_task = combined_tasks[0]
    decoder = decoders[0]
    combined_test_input = combined_task['test'][0]['input']
    
    print(f"✅ Generated combined task")
    print(f"   Original: {len(original_test_input[0])}x{len(original_test_input)}")
    print(f"   Combined: {len(combined_test_input[0])}x{len(combined_test_input)}")
    print(f"   Decoder: {decoder.get('method')}, {len(decoder.get('variant_transformations', []))} variants")
    
    result['combined_task'] = combined_task
    result['decoder'] = decoder
    result['augmentation_info'] = {
        'method': method,
        'original_size': f"{len(original_test_input[0])}x{len(original_test_input)}",
        'combined_size': f"{len(combined_test_input[0])}x{len(combined_test_input)}",
        'decoder_method': decoder.get('method'),
        'num_variants': len(decoder.get('variant_transformations', []))
    }
    result['steps'].append("✅ Combine augmentation created")
    
    # Manually prepare inference data to ensure the correct 'combine' decoder is used
    print("\n3. Manually preparing inference data...")
    inference_data_dict = {
        task_key: {
            'tasks': [combined_task],
            'decs': [decoder]
        }
    }
    print("✅ Inference data prepared for prediction")
    result['steps'].append("✅ Inference data manually prepared")
    
    # Run actual model prediction
    print("\n4. Running ACTUAL model inference...")
    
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
            inference_data_dict,   # Pass the manually created dict
            [task_key],
            prediction_settings
        )
        
        if not raw_predictions:
            error_msg = "No predictions returned"
            print(f"❌ {error_msg}")
            result['error'] = error_msg
            # Do not return immediately, generate report anyway
            # return result
        else:
            print(f"✅ Received predictions from model")
            print(f"   Tasks with predictions: {list(raw_predictions.keys())}")
            result['steps'].append("✅ Model inference completed")
        
            # Show raw prediction structure
            if task_key in raw_predictions:
                task_predictions = raw_predictions[task_key]
                print(f"   Predictions for {task_key}: {len(task_predictions)}")
                
                result['predictions'] = []
                for pred_idx, pred in enumerate(task_predictions):
                    pred_info = {
                        'id': pred_idx + 1,
                        'num_texts': len(pred.get('texts', [])),
                        'decoder_keys': list(pred.get('decoder', {}).keys()),
                    }
                    if pred.get('texts'):
                        pred_info['sample_text'] = pred['texts'][0][:100] + "..."
                    result['predictions'].append(pred_info)
        
    except Exception as e:
        error_msg = f"Model inference failed: {e}"
        print(f"❌ {error_msg}")
        print("   Error details:", str(e))
        if IS_LOCAL and 'local-dummy-model' in model_path:
            print("   Note: Local dummy model requires full pipeline setup")
        result['error'] = error_msg
        result['steps'].append("❌ Model inference failed")
        return result # Return here if inference itself crashed
    
    # Process predictions
    print("\n5. Processing model predictions...")
    
    try:
        all_decoded_grids = []
        grid_details = result['grid_details']
        raw_output_grids_info = result['raw_output_grids']
        
        if task_key in raw_predictions:
            task_predictions = raw_predictions[task_key]
            
            for pred_idx, prediction_item in enumerate(task_predictions):
                texts = prediction_item.get('texts', [])
                pred_decoder = prediction_item.get('decoder', {})
                
                print(f"   Processing prediction {pred_idx + 1}: {len(texts)} outputs")
                
                for text_idx, raw_text in enumerate(texts):
                    
                    # Initialize raw text info dictionary to log raw output even if parsing fails
                    raw_text_info = {
                        'prediction_id': pred_idx + 1,
                        'text_id': text_idx + 1,
                        'raw_text': raw_text,
                        'grid': None,
                        'size': "N/A (Parse Failed)"
                    }
                    
                    try:
                        if pred_decoder.get('type') == 'combine':
                            # For 'combine', the decoder handles parsing from text and splitting
                            # Use apply_decoder_multi_task to get intermediate steps for visualization
                            split_grids, combined_grid = combine_aug.apply_decoder_multi_task(raw_text, pred_decoder)
                            
                            if combined_grid:
                                # Update info if parsing was successful
                                raw_text_info['grid'] = combined_grid
                                raw_text_info['size'] = f"{len(combined_grid[0])}x{len(combined_grid)}" if combined_grid and combined_grid[0] else "0x0"
                            
                            # Store the raw output info (including text and maybe the grid)
                            raw_output_grids_info.append(raw_text_info)

                            if split_grids:
                                all_decoded_grids.extend(split_grids)
                                print(f"     Text {text_idx + 1}: Parsed and decoded to {len(split_grids)} grids")
                                for grid_idx, grid in enumerate(split_grids):
                                    variant_info = pred_decoder.get('variant_transformations', [{}])[grid_idx] if grid_idx < len(pred_decoder.get('variant_transformations', [])) else {}
                                    variant_type = variant_info.get('type', 'unknown')
                                    
                                    grid_details.append({
                                        'prediction_id': pred_idx + 1,
                                        'text_id': text_idx + 1,
                                        'grid_id': grid_idx + 1,
                                        'variant_type': variant_type,
                                        'grid': grid,
                                        'size': f"{len(grid[0])}x{len(grid)}" if grid and grid[0] else "0x0"
                                    })
                                    print_grid_summary(grid, f"      Grid {grid_idx + 1} ({variant_type})")
                            else:
                                print(f"     Text {text_idx + 1}: Failed to parse or split combined grid from text.")

                        else:
                            # Standard path for other augmentations
                            parsed_grid = output_to_grid(raw_text)
                            
                            # Update raw text info for standard path
                            if parsed_grid and is_valid_prediction(parsed_grid):
                                 raw_text_info['grid'] = parsed_grid
                                 raw_text_info['size'] = f"{len(parsed_grid[0])}x{len(parsed_grid)}" if parsed_grid and parsed_grid[0] else "0x0"
                            raw_output_grids_info.append(raw_text_info)

                            if parsed_grid and is_valid_prediction(parsed_grid):
                                decoded_grid = apply_decoder_description(parsed_grid, pred_decoder)
                                all_decoded_grids.append(decoded_grid)
                                grid_details.append({
                                    'prediction_id': pred_idx + 1,
                                    'text_id': text_idx + 1,
                                    'grid_id': 1,
                                    'variant_type': pred_decoder.get('type', 'unknown'),
                                    'grid': decoded_grid,
                                    'size': f"{len(decoded_grid[0])}x{len(decoded_grid)}" if decoded_grid and decoded_grid[0] else "0x0"
                                })
                                print(f"     Text {text_idx + 1}: Parsed and decoded (type: {pred_decoder.get('type', 'none')})")
                                print_grid_summary(decoded_grid, "      Grid")
                            else:
                                print(f"     Text {text_idx + 1}: Failed to parse or invalid")
                    
                    except Exception as e:
                        print(f"     Text {text_idx + 1}: Processing error: {e}")
                        # Ensure raw text info is logged even if processing crashes
                        if raw_text_info not in raw_output_grids_info:
                             raw_output_grids_info.append(raw_text_info)

        
        if not all_decoded_grids:
            error_msg = "No successfully decoded grids"
            print(f"❌ {error_msg}")
            result['error'] = error_msg
            # Proceed to voting even if empty
        else:
             result['steps'].append("✅ Predictions processed and decoded")

        
    except Exception as e:
        error_msg = f"Prediction processing failed: {e}"
        print(f"❌ {error_msg}")
        result['error'] = error_msg
        # Proceed to voting even if error occurred
    
    # 6. Voting (if multiple grids)
    print("\n6. Ensemble voting...")
    
    if len(all_decoded_grids) > 0:
        # Filter for valid grids before voting
        valid_candidates = [g for g in all_decoded_grids if is_grid(g)]

        if valid_candidates:
             # Simple grid-based voting
            grid_votes = Counter(str(g) for g in valid_candidates)
            
            # Find winner
            winner_str, winning_votes = grid_votes.most_common(1)[0]
            
            try:
                winner_grid = ast.literal_eval(winner_str)
            except (ValueError, SyntaxError):
                print("❌ Error evaluating winner grid string, using first valid candidate as fallback.")
                winner_grid = valid_candidates[0]

            
            print(f"✅ Voting completed")
            print(f"   Winner: {winning_votes}/{len(valid_candidates)} votes")
            print(f"   Unique solutions: {len(grid_votes)}")
            
            print_grid_summary(winner_grid, "Final Ensemble Solution")
            
            result['voting_results'] = {
                'total_grids': len(valid_candidates),
                'winning_votes': winning_votes,
                'unique_solutions': len(grid_votes),
                'confidence': (winning_votes / len(valid_candidates) * 100) if valid_candidates else 0,
                'winner_grid': winner_grid
            }
            result['steps'].append("✅ Ensemble voting completed")
            result['success'] = True
        else:
            print("❌ No valid grids available for voting.")
            result['success'] = False

    else:
        print(f"❌ No grids available for voting.")
        result['success'] = False
    
    print("\n✅ ACTUAL MODEL PIPELINE TEST COMPLETE")
    return result


def create_actual_model_pipeline_html(result, output_dir):
    """Create HTML visualization showing actual model pipeline results."""
    
    # Do not check for result['success'] here - generate report anyway
    
    task_id = result['task_id']
    original_task = result['original_task']
    combined_task = result.get('combined_task')
    model_info = result.get('model_info', {})
    augmentation_info = result.get('augmentation_info', {})
    predictions = result.get('predictions', [])
    raw_output_grids = result.get('raw_output_grids', [])
    grid_details = result.get('grid_details', [])
    voting_results = result.get('voting_results', {})
    steps = result.get('steps', [])
    
    print(f"Creating actual model pipeline visualization for {task_id}...")
    print(f"   - Predictions: {len(predictions)}")
    print(f"   - Raw Output Grids Info: {len(raw_output_grids)}")
    print(f"   - Decoded Grid Details: {len(grid_details)}")
    print(f"   - Visualization available: {VISUALIZATION_AVAILABLE}")
    
    html_sections = []
    
    # 1. Pipeline Overview
    pipeline_status = "✅ SUCCESS" if result.get('success') else f"❌ FAILED: {result.get('error', 'Unknown error')}"
    overview_html = f"""
    <div class="section">
        <h3>1. Pipeline Overview</h3>
        <div class="pipeline-status {'success' if result.get('success') else 'error'}">
            <h4>Status: {pipeline_status}</h4>
        </div>
        <div class="pipeline-steps">
            <h4>Execution Steps:</h4>
            <ul>
                {''.join([f"<li>{step}</li>" for step in steps])}
            </ul>
        </div>
        <div class="model-info">
            <h4>Model Configuration:</h4>
            <ul>
                <li><strong>Model Path:</strong> {model_info.get('path', 'Unknown')}</li>
                <li><strong>Environment:</strong> {'Local' if model_info.get('is_local') else 'Production'}</li>
                <li><strong>Settings Available:</strong> {'Yes' if model_info.get('settings_available') else 'No'}</li>
            </ul>
        </div>
    </div>
    """
    html_sections.append(overview_html)
    
    # 2. Original task visualization
    if VISUALIZATION_AVAILABLE:
        try:
            orig_train_in = [ex['input'] for ex in original_task.get('train', [])]
            orig_train_out = [ex['output'] for ex in original_task.get('train', [])]
            orig_test_in = [ex['input'] for ex in original_task.get('test', [])]
            orig_test_out = [ex.get('output', []) for ex in original_task.get('test', [])]
            
            orig_img = plot_riddle_two_rows(orig_train_in, orig_train_out, orig_test_in, orig_test_out, 
                                            gridlines=True, return_base64=True, max_train_pairs=3)
            
            html_sections.append(f"""
            <div class="section">
                <h3>2. Original Task</h3>
                <img src="data:image/png;base64,{orig_img}" alt="Original Task" class="task-image">
            </div>
            """)
        except Exception as e:
            print(f"Failed to create original task visualization: {e}")
    
    # 3. Combined task visualization
    if VISUALIZATION_AVAILABLE and combined_task:
        try:
            comb_train_in = [ex['input'] for ex in combined_task.get('train', [])]
            comb_train_out = [ex['output'] for ex in combined_task.get('train', [])]
            comb_test_in = [ex['input'] for ex in combined_task.get('test', [])]
            comb_test_out = [ex.get('output', []) for ex in combined_task.get('test', [])]
            
            comb_img = plot_riddle_two_rows(comb_train_in, comb_train_out, comb_test_in, comb_test_out, 
                                            gridlines=True, return_base64=True, max_train_pairs=3)
            
            aug_info = augmentation_info
            html_sections.append(f"""
            <div class="section">
                <h3>3. Combined Task (Augmented Input)</h3>
                <img src="data:image/png;base64,{comb_img}" alt="Combined Task" class="task-image">
                <div class="augmentation-details">
                    <h4>Augmentation Details:</h4>
                    <ul>
                        <li><strong>Method:</strong> {aug_info.get('method', 'Unknown')}</li>
                        <li><strong>Original Size:</strong> {aug_info.get('original_size', 'Unknown')}</li>
                        <li><strong>Combined Size:</strong> {aug_info.get('combined_size', 'Unknown')}</li>
                        <li><strong>Decoder Method:</strong> {aug_info.get('decoder_method', 'Unknown')}</li>
                        <li><strong>Variants:</strong> {aug_info.get('num_variants', 0)}</li>
                    </ul>
                </div>
            </div>
            """)
        except Exception as e:
            print(f"Failed to create combined task visualization: {e}")
    
    # 4. Model predictions summary
    if predictions:
        pred_html = ""
        for pred in predictions:
            pred_html += f"""
            <div class="prediction-item">
                <h5>Prediction {pred['id']}</h5>
                <ul>
                    <li><strong>Text Outputs:</strong> {pred['num_texts']}</li>
                    <li><strong>Decoder Keys:</strong> {', '.join(pred['decoder_keys'])}</li>
                    <li><strong>Sample Text:</strong> <code>{pred.get('sample_text', 'N/A')}</code></li>
                </ul>
            </div>
            """
        
        html_sections.append(f"""
        <div class="section">
            <h3>4. Model Predictions</h3>
            <p>The model generated {len(predictions)} prediction sets:</p>
            <div class="predictions-container">
                {pred_html}
            </div>
        </div>
        """)
    else:
        html_sections.append(f"""
        <div class="section">
            <h3>4. Model Predictions</h3>
            <div class="no-predictions">
                <p>⚠️ No predictions were generated by the model.</p>
            </div>
        </div>
        """)
        
    # 5. Raw Model Output Grids (and Raw Text if parsing failed)
    if raw_output_grids:
        grid_html = ""
        for detail in raw_output_grids:
            grid_img = None
            if detail.get('grid'):
                grid_img = create_grid_visualization(detail['grid'], f"Raw P{detail['prediction_id']} T{detail['text_id']}") if VISUALIZATION_AVAILABLE else None
            
            if grid_img:
                grid_html += f"""
                <div class="raw-output-grid-item">
                    <img src="data:image/png;base64,{grid_img}" alt="Grid from P{detail['prediction_id']} T{detail['text_id']}" class="grid-image">
                    <p><strong>Raw from P{detail['prediction_id']} T{detail['text_id']}</strong></p>
                    <p>Size: {detail['size']}</p>
                </div>
                """
            else:
                # Display raw text if grid visualization failed or grid is missing (parsing failed)
                raw_text_display = detail.get('raw_text', 'N/A')
                grid_html += f"""
                <div class="raw-output-grid-item">
                    <div class="grid-placeholder">Parse Failed</div>
                    <p><strong>Raw from P{detail['prediction_id']} T{detail['text_id']}</strong></p>
                    <p>Size: {detail['size']}</p>
                    <p><strong>Raw Text Output:</strong></p>
                    <code class="raw-text-output">{raw_text_display}</code>
                </div>
                """
        
        html_sections.append(f"""
        <div class="section">
            <h3>5. Raw Model Output Grid(s) / Text</h3>
            <p>The model produced {len(raw_output_grids)} output(s). If parsing failed, raw text is shown:</p>
            <div class="raw-output-container">
                {grid_html}
            </div>
        </div>
        """)

    # 6. Decoded grids (split from raw outputs)
    if grid_details:
        grid_html = ""
        for detail in grid_details:
            grid_img = create_grid_visualization(detail['grid'], f"Decoded P{detail['prediction_id']} G{detail['grid_id']}") if VISUALIZATION_AVAILABLE else None
            
            if grid_img:
                grid_html += f"""
                <div class="decoded-grid">
                    <img src="data:image/png;base64,{grid_img}" alt="Grid {detail['grid_id']}" class="grid-image">
                    <p><strong>P{detail['prediction_id']} G{detail['grid_id']}</strong></p>
                </div>
                """
            else:
                grid_html += f"""
                <div class="decoded-grid">
                    <div class="grid-placeholder">Grid {detail['grid_id']}</div>
                    <p><strong>P{detail['prediction_id']} G{detail['grid_id']}</strong></p>
                </div>
                """
        
        total_grids = len(grid_details)
        html_sections.append(f"""
        <div class="section">
            <h3>6. Decoded Grids (Split for Voting)</h3>
            <p>The raw output grids were split into the following {total_grids} sub-grid(s) for voting:</p>
            <div class="decoded-grids-container">
                {grid_html}
            </div>
        </div>
        """)
    
    # 7. Voting results
    if voting_results and result.get('success'):
        if 'winner_grid' in voting_results:
            winner_img = create_grid_visualization(voting_results['winner_grid'], "Ensemble Winner") if VISUALIZATION_AVAILABLE else None
            
            winner_display = f'<img src="data:image/png;base64,{winner_img}" alt="Winner Grid" class="winner-image">' if winner_img else '<div class="grid-placeholder winner">Winner Grid</div>'
            
            html_sections.append(f"""
            <div class="section">
                <h3>7. Ensemble Voting Results</h3>
                <div class="voting-result">
                    <div class="voting-stats">
                        <h4>Voting Statistics</h4>
                        <ul>
                            <li><strong>Total Grids for Voting:</strong> {voting_results['total_grids']}</li>
                            <li><strong>Winning Votes:</strong> {voting_results['winning_votes']}/{voting_results['total_grids']}</li>
                            <li><strong>Unique Solutions:</strong> {voting_results['unique_solutions']}</li>
                            <li><strong>Confidence:</strong> {voting_results['confidence']:.1f}%</li>
                        </ul>
                    </div>
                    <div class="winner-grid">
                        <h4>Final Solution</h4>
                        {winner_display}
                    </div>
                </div>
            </div>
            """)
        elif 'single_result' in voting_results:
            single_img = create_grid_visualization(voting_results['single_result'], "Single Result") if VISUALIZATION_AVAILABLE else None
            
            single_display = f'<img src="data:image/png;base64,{single_img}" alt="Single Result" class="winner-image">' if single_img else '<div class="grid-placeholder winner">Single Result</div>'
            
            html_sections.append(f"""
            <div class="section">
                <h3>7. Single Prediction Result</h3>
                <div class="single-result">
                    <p>Only one prediction was generated:</p>
                    {single_display}
                </div>
            </div>
            """)
    else:
         html_sections.append(f"""
            <div class="section">
                <h3>7. Voting Results</h3>
                <div class="no-predictions">
                    <p>⚠️ No valid grids were available for voting.</p>
                </div>
            </div>
            """)

    
    # CSS styles
    css_styles = """
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f8f9fa; }
        .header { background-color: #2c3e50; color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }
        .section { background-color: white; margin: 20px 0; padding: 20px; border-radius: 8px; 
                   box-shadow: 0 2px 4px rgba(0,0,0,0.1); border-left: 4px solid #3498db; }
        .task-image { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }
        .pipeline-status.success { background-color: #d4edda; color: #155724; padding: 10px; border-radius: 4px; }
        .pipeline-status.error { background-color: #f8d7da; color: #721c24; padding: 10px; border-radius: 4px; }
        .pipeline-steps ul, .model-info ul, .augmentation-details ul { margin: 10px 0; padding-left: 20px; }
        .predictions-container { display: flex; flex-wrap: wrap; gap: 15px; }
        .prediction-item { background-color: #f8f9fa; padding: 15px; border-radius: 4px; flex: 1; min-width: 300px; }
        .no-predictions { background-color: #fff3cd; border: 1px solid #ffeaa7; padding: 15px; border-radius: 4px; }
        .raw-output-container { display: flex; flex-wrap: wrap; justify-content: center; gap: 20px; }
        .raw-output-grid-item { text-align: center; }
        .decoded-grids-container { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; }
        .decoded-grid { text-align: center; padding: 10px; border: 1px solid #ddd; border-radius: 4px; }
        .grid-image { max-width: 100%; height: auto; border: 1px solid #ddd; }
        .grid-placeholder { width: 120px; height: 120px; background-color: #f0f0f0; border: 2px dashed #ccc; 
                            display: flex; align-items: center; justify-content: center; margin: 0 auto; color: #666; }
        .grid-placeholder.winner { width: 200px; height: 200px; }
        .voting-result { display: flex; gap: 20px; align-items: flex-start; }
        .voting-stats { flex: 1; }
        .winner-grid { flex: 1; text-align: center; }
        .winner-image { max-width: 200px; height: auto; border: 2px solid #28a745; border-radius: 4px; }
        .single-result { text-align: center; }
        h1, h2, h3 { color: #2c3e50; }
        code { background-color: #f8f9fa; padding: 2px 4px; border-radius: 3px; font-family: monospace; white-space: pre-wrap; word-break: break-all; }
        .raw-text-output { display: block; white-space: pre-wrap; word-break: break-all; background-color: #eee; padding: 10px; margin-top: 5px; max-width: 400px; overflow-x: auto; }
    </style>
    """
    
    # Create complete HTML
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Actual Model Pipeline Test Results - {task_id}</title>
        <meta charset="utf-8">
        {css_styles}
    </head>
    <body>
        <div class="header">
            <h1>🚀 Actual Model Pipeline Test Results</h1>
            <p>Task: {task_id}</p>
            <p>This report shows the results of running the combine augmentation with the actual model inference pipeline</p>
        </div>
        
        {''.join(html_sections)}
        
        <div class="footer" style="margin-top: 40px; text-align: center; color: #666;">
            <p>Generated by Actual Model Pipeline Test Suite</p>
        </div>
    </body>
    </html>
    """
    
    # Write HTML report
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    report_path = output_path / f"actual_model_pipeline_{task_id}.html"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(full_html)
    
    return str(report_path)


def main():
    """Main function to test actual model pipeline with HTML visualization."""
    parser = argparse.ArgumentParser(description="Test actual model pipeline with HTML visualization")
    parser.add_argument('--num-tasks', type=int, default=1, help='Number of tasks to test (default: 1)')
    parser.add_argument('--output-dir', type=str, default='actual_model_pipeline_test', 
                        help='Output directory (default: actual_model_pipeline_test)')
    
    args = parser.parse_args()
    
    print("=== Actual Model Pipeline Test with HTML Visualization ===")
    print(f"Testing {args.num_tasks} tasks")
    
    if not VISUALIZATION_AVAILABLE:
        print("⚠️  Note: Visualization libraries not available - HTML will have text placeholders")
    
    # Load test data
    data_path = get_data_path()
    train_data = load_data(data_path, limit=args.num_tasks)
    
    if not train_data:
        print("ERROR: No training data loaded")
        return 1
    
    task_keys = list(train_data.keys())[:args.num_tasks]
    print(f"Loaded {len(task_keys)} tasks: {task_keys}")
    
    # Test each task
    all_reports = []
    
    for task_idx, task_key in enumerate(task_keys):
        print(f"\n{'='*60}")
        print(f"TESTING TASK {task_idx + 1}/{len(task_keys)}: {task_key}")
        print(f"{'='*60}")
        
        task = train_data[task_key]
        
        # Run actual model pipeline test
        result = run_actual_model_pipeline_with_visualization(task_key, task, args.output_dir)
        
        # Create HTML visualization
        report_path = create_actual_model_pipeline_html(result, args.output_dir)
        
        if report_path:
            all_reports.append(report_path)
            print(f"\n✓ Report generated: {report_path}")
        else:
            print(f"\n✗ Failed to generate report for {task_key}")
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"✓ Tasks tested: {len(task_keys)}")
    print(f"✓ Reports generated: {len(all_reports)}")
    
    if all_reports:
        print(f"\n📁 Generated reports:")
        for report in all_reports:
            print(f"   - {report}")
        print(f"\n🌐 Open these files in a web browser to view the actual model pipeline results")
        print(f"🎯 These reports show how the combine augmentation works with real model inference!")
    
    return 0


if __name__ == "__main__":
    exit(main())