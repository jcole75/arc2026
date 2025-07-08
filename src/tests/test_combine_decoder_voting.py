#!/usr/bin/env python3
"""
Test script for combine augmentation decoder and voting functionality.
Tests the complete pipeline: encode → decode → vote across multiple predictions.

Usage: python -m src.tests.test_combine_decoder_voting [--num-tasks N]
"""

import sys
import os
import argparse
from pathlib import Path
import copy

# Add src to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.config import get_data_path
from src.modules.data_loader import load_data
from src.modules.augmentation_framework import AugmentationManager, apply_decoder_description_flexible
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from src.modules.visuals import plot_riddle_two_rows

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def test_combine_encode_decode_cycle(task, method, num_combine, task_id="test"):
    """Test the complete encode-decode cycle for combine augmentation."""
    print(f"\n=== Testing Encode-Decode Cycle ===")
    print(f"Method: {method}, Combinations: {num_combine}")
    
    # Get combine augmentation
    manager = AugmentationManager()
    combine_aug = manager.augmentations.get('combine')
    
    if not combine_aug:
        print("ERROR: Combine augmentation not found!")
        return None
    
    # Step 1: ENCODE - Generate combined task
    print(f"Step 1: Encoding original task using {method}...")
    try:
        combined_tasks, decoders = combine_aug.augment(task, 1, method=method, num_to_combine=num_combine)
        
        if not combined_tasks or not decoders:
            print("  ✗ Failed to generate combined task")
            return None
            
        combined_task = combined_tasks[0]
        decoder = decoders[0]
        
        print(f"  ✓ Successfully created combined task")
        print(f"  ✓ Decoder: {decoder}")
        
        # Get the combined test input (this is what the model would see)
        combined_test_input = combined_task['test'][0]['input']
        print(f"  ✓ Combined test input size: {len(combined_test_input[0])}x{len(combined_test_input)}")
        
    except Exception as e:
        print(f"  ✗ Encoding failed: {e}")
        return None
    
    # Step 2: SIMULATE MODEL PREDICTION - Create a mock prediction
    print(f"\nStep 2: Simulating model prediction...")
    try:
        # For testing, we'll use the combined test output if available, 
        # or create a mock prediction with the same structure
        if combined_task['test'][0].get('output'):
            # Use the actual combined output (for TTT scenarios)
            mock_prediction = combined_task['test'][0]['output']
            print(f"  ✓ Using actual combined output as mock prediction")
        else:
            # Create a mock prediction with the same dimensions as input
            mock_prediction = copy.deepcopy(combined_test_input)
            # Modify it slightly to simulate a model prediction
            for i in range(len(mock_prediction)):
                for j in range(len(mock_prediction[i])):
                    mock_prediction[i][j] = (mock_prediction[i][j] + 1) % 10
            print(f"  ✓ Created mock prediction with modified colors")
        
        print(f"  ✓ Mock prediction size: {len(mock_prediction[0])}x{len(mock_prediction)}")
        
    except Exception as e:
        print(f"  ✗ Mock prediction creation failed: {e}")
        return None
    
    # Step 3: DECODE - Split the prediction back into constituent parts
    print(f"\nStep 3: Decoding combined prediction...")
    try:
        # For combine augmentation, we need to use the multi-task decoder to get all grids
        manager = AugmentationManager()
        combine_aug = manager.augmentations.get('combine')
        if combine_aug and decoder.get('type') == 'combine':
            decoded_grids = combine_aug.apply_decoder_multi_task(mock_prediction, decoder)
        else:
            # Use the regular decoder for other types
            decoded_grids = apply_decoder_description_flexible(mock_prediction, decoder)
        
        if isinstance(decoded_grids, list) and len(decoded_grids) > 0:
            print(f"  ✓ Successfully decoded into {len(decoded_grids)} grids")
            for i, grid in enumerate(decoded_grids):
                if isinstance(grid, list) and len(grid) > 0:
                    print(f"    Grid {i+1}: {len(grid[0])}x{len(grid)}")
                else:
                    print(f"    Grid {i+1}: Invalid structure")
        else:
            print(f"  ✗ Decoding failed - invalid result: {type(decoded_grids)}")
            return None
            
    except Exception as e:
        print(f"  ✗ Decoding failed: {e}")
        return None
    
    # Step 4: VALIDATION - Check if decode reverses encode
    print(f"\nStep 4: Validating encode-decode consistency...")
    try:
        # Get original test inputs for comparison
        original_test_inputs = [ex['input'] for ex in task['test']]
        
        if len(decoded_grids) != num_combine:
            print(f"  ⚠ Warning: Expected {num_combine} decoded grids, got {len(decoded_grids)}")
        
        # Check dimensions match expectations
        original_sizes = decoder.get('original_sizes', [])
        validation_passed = True
        
        for i, (decoded_grid, expected_size) in enumerate(zip(decoded_grids, original_sizes)):
            if isinstance(decoded_grid, list) and len(decoded_grid) > 0:
                actual_height = len(decoded_grid)
                actual_width = len(decoded_grid[0]) if decoded_grid else 0
                expected_height = expected_size.get('height', 0)
                expected_width = expected_size.get('width', 0)
                
                if actual_height == expected_height and actual_width == expected_width:
                    print(f"    Grid {i+1}: ✓ Dimensions match ({actual_width}x{actual_height})")
                else:
                    print(f"    Grid {i+1}: ✗ Dimension mismatch - got {actual_width}x{actual_height}, expected {expected_width}x{expected_height}")
                    validation_passed = False
            else:
                print(f"    Grid {i+1}: ✗ Invalid grid structure")
                validation_passed = False
        
        if validation_passed:
            print(f"  ✓ All decoded grids have correct dimensions")
        else:
            print(f"  ✗ Some decoded grids have incorrect dimensions")
        
    except Exception as e:
        print(f"  ✗ Validation failed: {e}")
        validation_passed = False
    
    return {
        'method': method,
        'num_combine': num_combine,
        'original_task': task,
        'combined_task': combined_task,
        'decoder': decoder,
        'mock_prediction': mock_prediction,
        'decoded_grids': decoded_grids,
        'validation_passed': validation_passed,
        'encode_success': True,
        'decode_success': True
    }


def grid_to_image(grid, cell_size=20):
    """
    Convert a grid to a base64-encoded PNG image using matplotlib.
    """
    try:
        import base64
        import io
        
        if not grid or not grid[0]:
            # Create a small placeholder image
            fig, ax = plt.subplots(figsize=(1, 1))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, 'Empty', ha='center', va='center')
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight', dpi=50)
            plt.close(fig)
            return base64.b64encode(buffer.getvalue()).decode()
        
        # ARC color palette
        colors = [
            '#000000',  # 0: black
            '#0074D9',  # 1: blue  
            '#FF4136',  # 2: red
            '#2ECC40',  # 3: green
            '#FFDC00',  # 4: yellow
            '#AAAAAA',  # 5: grey
            '#F012BE',  # 6: magenta
            '#FF851B',  # 7: orange
            '#7FDBFF',  # 8: sky
            '#870C25'   # 9: brown
        ]
        
        # Create figure
        height, width = len(grid), len(grid[0])
        fig, ax = plt.subplots(figsize=(width * cell_size/100, height * cell_size/100))
        
        # Create color array
        color_array = np.zeros((height, width, 3))
        for i in range(height):
            for j in range(width):
                color_val = grid[i][j] % len(colors)
                hex_color = colors[color_val]
                # Convert hex to RGB
                r = int(hex_color[1:3], 16) / 255.0
                g = int(hex_color[3:5], 16) / 255.0
                b = int(hex_color[5:7], 16) / 255.0
                color_array[i, j] = [r, g, b]
        
        ax.imshow(color_array)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')
        
        # Save to base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
        plt.close(fig)
        return base64.b64encode(buffer.getvalue()).decode()
        
    except Exception as e:
        print(f"Error creating grid image: {e}")
        return ""


def create_voting_grid_image(grid, vote_counts, num_predictions, cell_size=30):
    """
    Create a grid image with vote counts overlaid on each cell.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        import base64
        import io
        
        if not grid or not grid[0]:
            # Create a small placeholder image
            img = Image.new('RGB', (50, 50), 'white')
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode()
        
        height, width = len(grid), len(grid[0])
        img_width, img_height = width * cell_size, height * cell_size
        
        # Create image
        img = Image.new('RGB', (img_width, img_height), 'white')
        draw = ImageDraw.Draw(img)
        
        # ARC color palette
        colors = [
            (0, 0, 0),        # 0: black
            (0, 116, 217),    # 1: blue  
            (255, 65, 54),    # 2: red
            (46, 204, 64),    # 3: green
            (255, 220, 0),    # 4: yellow
            (170, 170, 170),  # 5: grey
            (240, 18, 190),   # 6: magenta
            (255, 133, 27),   # 7: orange
            (127, 219, 255),  # 8: sky
            (135, 12, 37)     # 9: brown
        ]
        
        # Try to load a font for vote counts
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=int(cell_size * 0.3))
        except:
            try:
                font = ImageFont.load_default()
            except:
                font = None
        
        # Draw each cell
        for i in range(height):
            for j in range(width):
                x1, y1 = j * cell_size, i * cell_size
                x2, y2 = x1 + cell_size, y1 + cell_size
                
                # Get color and vote count
                color_val = grid[i][j] if i < len(grid) and j < len(grid[i]) else 0
                vote_count = vote_counts[i][j] if i < len(vote_counts) and j < len(vote_counts[i]) else 0
                
                # Draw cell background
                color = colors[color_val % len(colors)]
                draw.rectangle([x1, y1, x2-1, y2-1], fill=color, outline='black')
                
                # Draw vote count if available and font is loaded
                if font and vote_count > 0:
                    vote_text = f"{vote_count}/{num_predictions}"
                    
                    # Calculate text position
                    try:
                        bbox = draw.textbbox((0, 0), vote_text, font=font)
                        text_width = bbox[2] - bbox[0]
                        text_height = bbox[3] - bbox[1]
                    except:
                        text_width = len(vote_text) * int(cell_size * 0.2)
                        text_height = int(cell_size * 0.3)
                    
                    text_x = x1 + (cell_size - text_width) // 2
                    text_y = y1 + (cell_size - text_height) // 2
                    
                    # Choose text color based on background brightness
                    brightness = sum(color) / 3
                    text_color = 'white' if brightness < 128 else 'black'
                    
                    # Draw vote count
                    draw.text((text_x, text_y), vote_text, fill=text_color, font=font)
        
        # Save to base64
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode()
        
    except Exception as e:
        print(f"Error creating voting grid image: {e}")
        # Fallback to regular grid image
        return grid_to_image(grid, cell_size)


def perform_grid_based_voting(grid_predictions):
    """
    Perform grid-based majority voting across multiple grid predictions.
    
    Returns:
        Tuple of (voted_grid, vote_info) where vote_info contains
        the voting statistics for the winning grid
    """
    if not grid_predictions:
        return [], {}
    
    # Convert grids to comparable format (tuples) and count occurrences
    grid_votes = {}
    for grid in grid_predictions:
        # Convert grid to tuple for hashing
        grid_tuple = tuple(tuple(row) for row in grid)
        grid_votes[grid_tuple] = grid_votes.get(grid_tuple, 0) + 1
    
    if not grid_votes:
        return [], {}
    
    # Find the grid with most votes
    winning_grid_tuple = max(grid_votes.keys(), key=lambda k: grid_votes[k])
    winning_votes = grid_votes[winning_grid_tuple]
    
    # Convert back to list format
    winning_grid = [list(row) for row in winning_grid_tuple]
    
    vote_info = {
        'winning_votes': winning_votes,
        'total_predictions': len(grid_predictions),
        'unique_grids': len(grid_votes),
        'all_vote_counts': dict(grid_votes)
    }
    
    return winning_grid, vote_info


def test_multi_prediction_voting(task, method, num_combine, num_predictions=3):
    """Test voting across multiple decoded predictions."""
    print(f"\n=== Testing Multi-Prediction Voting ===")
    print(f"Method: {method}, Combinations: {num_combine}, Predictions: {num_predictions}")
    
    # Get combine augmentation
    manager = AugmentationManager()
    combine_aug = manager.augmentations.get('combine')
    
    # Generate a combined task
    combined_tasks, decoders = combine_aug.augment(task, 1, method=method, num_to_combine=num_combine)
    if not combined_tasks:
        print("  ✗ Failed to generate combined task for voting test")
        return None
    
    combined_task = combined_tasks[0]
    decoder = decoders[0]
    combined_test_input = combined_task['test'][0]['input']
    
    print(f"  ✓ Generated combined task for voting test")
    
    # Generate multiple mock predictions
    # Generate multiple mock test OUTPUT predictions (simulating different model predictions)
    # In real inference, we would have multiple model predictions for the same test input
    all_decoded_predictions = []
    
    # Generate the expected test output size from the original task for reference
    original_test_output_size = None
    if 'test' in task and len(task['test']) > 0 and 'output' in task['test'][0]:
        orig_out = task['test'][0]['output']
        original_test_output_size = (len(orig_out[0]), len(orig_out))
    else:
        # Use test input size as fallback
        orig_in = task['test'][0]['input']
        original_test_output_size = (len(orig_in[0]), len(orig_in))
    
    for pred_idx in range(num_predictions):
        print(f"\n  Mock output prediction {pred_idx + 1}/{num_predictions}:")
        
        # Create a mock combined test OUTPUT prediction 
        # In reality, this would be the model's prediction for the combined test input
        mock_combined_output = copy.deepcopy(combined_test_input)  # Start with test input as base
        
        # Apply different modifications to simulate different model output predictions
        for i in range(len(mock_combined_output)):
            for j in range(len(mock_combined_output[i])):
                # Different modifications for each prediction to simulate model variance
                if pred_idx == 0:
                    mock_combined_output[i][j] = (mock_combined_output[i][j] + 1) % 10
                elif pred_idx == 1:
                    mock_combined_output[i][j] = (mock_combined_output[i][j] + 2) % 10
                else:
                    mock_combined_output[i][j] = (mock_combined_output[i][j] + pred_idx) % 10
        
        # Decode this mock output prediction
        try:
            # Use multi-task decoder for combine augmentation
            manager = AugmentationManager()
            combine_aug = manager.augmentations.get('combine')
            if combine_aug and decoder.get('type') == 'combine':
                decoded_grids = combine_aug.apply_decoder_multi_task(mock_combined_output, decoder)
            else:
                decoded_grids = apply_decoder_description_flexible(mock_combined_output, decoder)
            if isinstance(decoded_grids, list) and len(decoded_grids) > 0:
                all_decoded_predictions.append(decoded_grids)
                print(f"    ✓ Decoded into {len(decoded_grids)} grids")
            else:
                print(f"    ✗ Decoding failed for mock prediction {pred_idx + 1}")
        except Exception as e:
            print(f"    ✗ Decoding failed for mock prediction {pred_idx + 1}: {e}")
    
    if not all_decoded_predictions:
        print("  ✗ No successful decoded predictions for voting")
        return None
    
    print(f"\n  ✓ Successfully decoded {len(all_decoded_predictions)} predictions")
    
    # Perform simple majority voting
    print(f"  Performing majority voting across {len(all_decoded_predictions)} predictions...")
    
    try:
        # For each grid position, collect all predictions and vote
        num_grids = len(all_decoded_predictions[0])
        voted_predictions = []
        
        for grid_idx in range(num_grids):
            print(f"    Voting for grid {grid_idx + 1}/{num_grids}...")
            
            # Get all predictions for this grid position
            grid_predictions = []
            for decoded_set in all_decoded_predictions:
                if grid_idx < len(decoded_set):
                    grid_predictions.append(decoded_set[grid_idx])
            
            if grid_predictions:
                # Perform grid-based majority voting
                voted_grid, vote_info = perform_grid_based_voting(grid_predictions)
                voted_predictions.append({
                    'grid': voted_grid,
                    'vote_info': vote_info
                })
                winning_votes = vote_info.get('winning_votes', 0)
                total_preds = vote_info.get('total_predictions', len(grid_predictions))
                print(f"      ✓ Voted grid size: {len(voted_grid[0])}x{len(voted_grid)} (won {winning_votes}/{total_preds} votes)")
            else:
                print(f"      ✗ No predictions available for grid {grid_idx + 1}")
        
        print(f"  ✓ Voting complete: {len(voted_predictions)} final predictions")
        
    except Exception as e:
        print(f"  ✗ Voting failed: {e}")
        return None
    
    # Extract just the grids for backward compatibility
    final_voted_grids = []
    for vote_result in voted_predictions:
        if isinstance(vote_result, dict) and 'grid' in vote_result:
            final_voted_grids.append(vote_result['grid'])
        else:
            final_voted_grids.append(vote_result)
    
    return {
        'method': method,
        'num_combine': num_combine,
        'num_predictions': num_predictions,
        'all_decoded_predictions': all_decoded_predictions,
        'voted_predictions': final_voted_grids,
        'vote_details': voted_predictions,  # Include detailed vote information
        'original_test_output_size': original_test_output_size,  # For reference
        'decoder': decoder,
        'voting_success': True
    }


def create_decoder_voting_visualization_html(encode_decode_result, voting_result, task_id, output_dir):
    """Create HTML visualization for decoder and voting test results."""
    
    if not encode_decode_result or not voting_result:
        print("Missing test results for visualization")
        return None
    
    html_sections = []
    
    # Encode-Decode Section
    try:
        original_task = encode_decode_result['original_task']
        combined_task = encode_decode_result['combined_task']
        mock_prediction = encode_decode_result['mock_prediction']
        decoded_grids = encode_decode_result['decoded_grids']
        decoder = encode_decode_result['decoder']
        
        # Get images
        orig_train_in = [ex['input'] for ex in original_task.get('train', [])]
        orig_train_out = [ex['output'] for ex in original_task.get('train', [])]
        orig_test_in = [ex['input'] for ex in original_task.get('test', [])]
        orig_test_out = [ex.get('output', []) for ex in original_task.get('test', [])]
        
        comb_train_in = [ex['input'] for ex in combined_task.get('train', [])]
        comb_train_out = [ex['output'] for ex in combined_task.get('train', [])]
        comb_test_in = [ex['input'] for ex in combined_task.get('test', [])]
        comb_test_out = [ex.get('output', []) for ex in combined_task.get('test', [])]
        
        orig_img = plot_riddle_two_rows(orig_train_in, orig_train_out, orig_test_in, orig_test_out, 
                                        gridlines=True, return_base64=True, max_train_pairs=3)
        comb_img = plot_riddle_two_rows(comb_train_in, comb_train_out, comb_test_in, comb_test_out, 
                                        gridlines=True, return_base64=True, max_train_pairs=3)
        
        # Mock prediction visualization
        pred_img = plot_riddle_two_rows([], [], [mock_prediction], [], 
                                        gridlines=True, return_base64=True)
        
        # Decoded grids visualization
        decoded_img = plot_riddle_two_rows([], [], decoded_grids, [], 
                                           gridlines=True, return_base64=True)
        
        encode_decode_html = f"""
        <div class="test-section">
            <h3>Encode-Decode Cycle Test</h3>
            
            <div class="pipeline-flow">
                <div class="step">
                    <h4>1. Original Task</h4>
                    <img src="data:image/png;base64,{orig_img}" alt="Original Task" class="task-image">
                </div>
                
                <div class="arrow">→</div>
                
                <div class="step">
                    <h4>2. Combined Task ({decoder.get('method', 'unknown')})</h4>
                    <img src="data:image/png;base64,{comb_img}" alt="Combined Task" class="task-image">
                </div>
                
                <div class="arrow">→</div>
                
                <div class="step">
                    <h4>3. Model Prediction (Mock)</h4>
                    <img src="data:image/png;base64,{pred_img}" alt="Mock Prediction" class="task-image">
                </div>
                
                <div class="arrow">→</div>
                
                <div class="step">
                    <h4>4. Decoded Grids</h4>
                    <img src="data:image/png;base64,{decoded_img}" alt="Decoded Grids" class="task-image">
                </div>
            </div>
            
            <div class="test-results">
                <h4>Test Results</h4>
                <ul>
                    <li><strong>Encoding:</strong> {'✓ Success' if encode_decode_result['encode_success'] else '✗ Failed'}</li>
                    <li><strong>Decoding:</strong> {'✓ Success' if encode_decode_result['decode_success'] else '✗ Failed'}</li>
                    <li><strong>Validation:</strong> {'✓ Passed' if encode_decode_result['validation_passed'] else '✗ Failed'}</li>
                    <li><strong>Method:</strong> {decoder.get('method', 'unknown')}</li>
                    <li><strong>Combinations:</strong> {decoder.get('num_combined', 'unknown')}</li>
                    <li><strong>Decoded Grids:</strong> {len(decoded_grids) if decoded_grids else 0}</li>
                </ul>
            </div>
        </div>
        """
        
        html_sections.append(encode_decode_html)
        
    except Exception as e:
        print(f"Failed to create encode-decode visualization: {e}")
    
    # Voting Section
    try:
        all_predictions = voting_result['all_decoded_predictions']
        voted_predictions = voting_result['voted_predictions']
        
        # Create voting visualization with actual vote results
        voting_boards_html = ""
        
        # Show all decoded grids from different model output predictions
        for pred_idx, prediction_set in enumerate(all_predictions):
            voting_boards_html += f"<h4>Model Output Prediction {pred_idx + 1} - Decoded Grids</h4>\n"
            voting_boards_html += "<div class='grid-row'>\n"
            for grid_idx, grid in enumerate(prediction_set):
                grid_img = grid_to_image(grid, cell_size=20)
                voting_boards_html += f"""
                <div class='grid-container'>
                    <h5>Decoded Grid {grid_idx + 1}</h5>
                    <img src="data:image/png;base64,{grid_img}" alt="Model Pred {pred_idx + 1} Grid {grid_idx + 1}" style="border: 1px solid #ccc; image-rendering: pixelated;">
                    <p class='grid-info'>Size: {len(grid[0])}x{len(grid)}</p>
                </div>
                """
            voting_boards_html += "</div>\n\n"
        
        # Show final voted results with grid-based voting statistics
        voting_boards_html += "<h4>Final Grid-Based Voting Results</h4>\n"
        voting_boards_html += "<p><strong>Grid-based voting: entire grids are voted on as units</strong></p>\n"
        voting_boards_html += "<div class='grid-row'>\n"
        
        for grid_idx, vote_result in enumerate(voted_predictions):
            if isinstance(vote_result, dict) and 'grid' in vote_result:
                voted_grid = vote_result['grid']
                vote_info = vote_result.get('vote_info', {})
                winning_votes = vote_info.get('winning_votes', 0)
                total_predictions = vote_info.get('total_predictions', len(all_predictions))
                unique_grids = vote_info.get('unique_grids', 1)
                
                # Create regular grid image
                grid_img = grid_to_image(voted_grid, cell_size=20)
                voting_boards_html += f"""
                <div class='grid-container'>
                    <h5>Voted Grid {grid_idx + 1}</h5>
                    <img src="data:image/png;base64,{grid_img}" alt="Voted Grid {grid_idx + 1}" style="border: 1px solid #ccc; image-rendering: pixelated;">
                    <p class='grid-info'>Size: {len(voted_grid[0])}x{len(voted_grid)}</p>
                    <p class='vote-info'><strong>Votes:</strong> {winning_votes}/{total_predictions} | <strong>Unique grids:</strong> {unique_grids}</p>
                </div>
                """
            else:
                # Fallback for old format
                grid_img = grid_to_image(vote_result, cell_size=20)
                voting_boards_html += f"""
                <div class='grid-container'>
                    <h5>Voted Grid {grid_idx + 1}</h5>
                    <img src="data:image/png;base64,{grid_img}" alt="Voted Grid {grid_idx + 1}" style="border: 1px solid #ccc; image-rendering: pixelated;">
                    <p class='grid-info'>Size: {len(vote_result[0])}x{len(vote_result)}</p>
                </div>
                """
        voting_boards_html += "</div>\n"
        
        voting_html = f"""
        <div class="test-section">
            <h3>Multi-Prediction Voting Test</h3>
            
            <div class="voting-summary">
                <h4>Voting Summary</h4>
                <ul>
                    <li><strong>Method:</strong> {voting_result['method']}</li>
                    <li><strong>Total Predictions:</strong> {len(all_predictions)}</li>
                    <li><strong>Grids per Prediction:</strong> {len(all_predictions[0]) if all_predictions else 0}</li>
                    <li><strong>Final Voted Grids:</strong> {len(voted_predictions)}</li>
                    <li><strong>Voting Status:</strong> {'✓ Success' if voting_result['voting_success'] else '✗ Failed'}</li>
                </ul>
            </div>
            
            <div class="voting-explanation">
                <h4>Voting Process Explanation</h4>
                <p>This test simulates multiple model predictions for the same combined test input. 
                Each model prediction is decoded back into constituent grids, and then 
                <strong>grid-based voting</strong> is performed where entire grids are compared as units.</p>
                <p>The winning grid for each position is the one that appears most frequently across all model predictions.</p>
            </div>
            
            <div class="voting-details">
                {voting_boards_html}
            </div>
        </div>
        """
        
        html_sections.append(voting_html)
        
    except Exception as e:
        print(f"Failed to create voting visualization: {e}")
    
    # Create complete HTML
    css_styles = """
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f8f9fa; }
        .header { background-color: #2c3e50; color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }
        .test-section { background-color: white; margin: 20px 0; padding: 20px; border-radius: 8px; 
                       box-shadow: 0 2px 4px rgba(0,0,0,0.1); border-left: 4px solid #28a745; }
        .pipeline-flow { display: flex; align-items: center; gap: 10px; margin: 20px 0; flex-wrap: wrap; }
        .step { flex: 1; text-align: center; min-width: 200px; }
        .arrow { font-size: 24px; font-weight: bold; color: #007bff; }
        .task-image { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }
        .test-results, .voting-summary, .prediction-details { 
            background-color: #f8f9fa; padding: 15px; border-radius: 4px; margin: 15px 0; 
        }
        .test-results ul, .voting-summary ul { margin: 10px 0; padding-left: 20px; }
        h1, h2, h3 { color: #2c3e50; }
        .success { color: #28a745; }
        .failure { color: #dc3545; }
    </style>
    """
    
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Combine Decoder & Voting Test - {task_id}</title>
        <meta charset="utf-8">
        {css_styles}
    </head>
    <body>
        <div class="header">
            <h1>Combine Augmentation: Decoder & Voting Test</h1>
            <p>Task: {task_id}</p>
            <p>Testing the complete pipeline: Encode → Decode → Vote</p>
        </div>
        
        <div class="content">
            {''.join(html_sections)}
        </div>
        
        <div class="footer" style="margin-top: 40px; text-align: center; color: #666;">
            <p>Generated by Combine Decoder & Voting Test Suite</p>
        </div>
    </body>
    </html>
    """
    
    # Write HTML report
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    report_path = output_path / f"combine_decoder_voting_{task_id}.html"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(full_html)
    
    return str(report_path)


def main():
    """Main function to test combine decoder and voting."""
    parser = argparse.ArgumentParser(description="Test combine decoder and voting")
    parser.add_argument('--num-tasks', type=int, default=1, help='Number of tasks to test (default: 1)')
    parser.add_argument('--output-dir', type=str, default='combine_decoder_voting_test', 
                       help='Output directory (default: combine_decoder_voting_test)')
    
    args = parser.parse_args()
    
    print("=== Combine Decoder & Voting Test ===")
    print(f"Testing {args.num_tasks} tasks")
    
    # Load test data
    data_path = get_data_path()
    train_data = load_data(data_path, limit=args.num_tasks)
    
    if not train_data:
        print("ERROR: No training data loaded")
        return 1
    
    task_keys = list(train_data.keys())[:args.num_tasks]
    print(f"Loaded {len(task_keys)} tasks: {task_keys}")
    
    # Test methods to verify
    methods_to_test = ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical']
    
    all_reports = []
    
    for task_idx, task_key in enumerate(task_keys):
        print(f"\n{'='*80}")
        print(f"TESTING TASK {task_idx + 1}/{len(task_keys)}: {task_key}")
        print(f"{'='*80}")
        
        task = train_data[task_key]
        
        for method in methods_to_test:
            print(f"\n{'-'*60}")
            print(f"Testing method: {method}")
            print(f"{'-'*60}")
            
            # Test encode-decode cycle
            encode_decode_result = test_combine_encode_decode_cycle(task, method, 2, task_key)
            
            # Test voting
            voting_result = test_multi_prediction_voting(task, method, 2, 3)
            
            # Create visualization
            if encode_decode_result or voting_result:
                report_path = create_decoder_voting_visualization_html(
                    encode_decode_result, voting_result, f"{task_key}_{method}", args.output_dir
                )
                
                if report_path:
                    all_reports.append(report_path)
                    print(f"\n✓ Report generated: {report_path}")
                else:
                    print(f"\n✗ Failed to generate report for {task_key}_{method}")
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"✓ Tasks tested: {len(task_keys)}")
    print(f"✓ Methods tested: {len(methods_to_test)}")
    print(f"✓ Reports generated: {len(all_reports)}")
    
    if all_reports:
        print(f"\n📁 Generated reports:")
        for report in all_reports:
            print(f"  - {report}")
        print(f"\n🌐 Open these files in a web browser to view the test results")
        print(f"🎯 These reports demonstrate the complete encode-decode-vote pipeline")
    
    return 0


if __name__ == "__main__":
    exit(main())