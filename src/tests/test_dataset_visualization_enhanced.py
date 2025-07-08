#!/usr/bin/env python3
"""
Enhanced test script to generate TTT and Inference datasets and visualize them with improved layout and statistics.
This replicates the debug mode dataset generation from main.py and creates an interactive web view with dataset statistics.

Usage: python -m src.tests.test_dataset_visualization_enhanced [--plots N] [--port PORT] [--no-server]
"""

import sys
import os
import argparse
import json
import csv
import http.server
import socketserver
import webbrowser
import threading
import time
import collections
from pathlib import Path

# Add src to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.config import TEST_MODE, TEST_MODE_TTT_ITEMS, TEST_MODE_INFERENCE_ITEMS, get_data_path, TEST_MODE_NUM_TASKS
from src.modules.data_loader import load_data
from src.modules.dataset_generator import make_datasets
from src.modules.visuals import visualize_nlp_riddle_two_rows
from src.modules.grid_utils import makeprompt, grid_to_string
from src.modules.transformations import get_n_augs, GEOM_FUNCTION_NAMES
import matplotlib
# Set non-interactive backend for headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import warnings
# Suppress matplotlib warnings about non-interactive backend
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')


def generate_datasets(num_ttt_items=50, num_inference_items=25):
    """
    Generate TTT and Inference datasets using the same mechanism as main.py.
    
    Args:
        num_ttt_items: Number of TTT items to generate
        num_inference_items: Number of inference items to generate
        
    Returns:
        tuple: (ttt_items, inference_data, task_data)
    """
    print(f"🔬 Generating datasets using main.py's data source...")
    print(f"   TTT items: {num_ttt_items}")
    print(f"   Inference items: {num_inference_items}")
    
    # Use the same data path and loading mechanism as main.py
    data_path = get_data_path()
    print(f"📁 Data source: {data_path}")
    
    # Load data with the same limit as main.py in test mode
    task_limit = TEST_MODE_NUM_TASKS
    task_data = load_data(data_path, limit=task_limit)
    
    if not task_data:
        print(f"❌ No data loaded from {data_path}")
        return None, None, None
    
    task_keys = list(task_data.keys())
    print(f"📋 Loaded {len(task_keys)} tasks from dataset")
    
    # Generate datasets using the same parameters as main.py
    ttt_items, inference_data, augmentation_stats = make_datasets(
        train_data=task_data,
        keys=task_keys,
        target_ttt=num_ttt_items,
        target_inference=num_inference_items,
        max_input_tokens=2048,
        max_target_tokens=512,
        model_path='local-dummy-model'  # Use dummy model path to avoid tokenizer issues
    )
    
    print(f"✅ Generated {len(ttt_items)} TTT items and {len(inference_data)} inference tasks")
    return ttt_items, inference_data, task_data


def compute_dataset_statistics(task_data, ttt_items, inference_data):
    """
    Compute comprehensive statistics about the dataset.
    
    Args:
        task_data: Original task data dictionary
        ttt_items: List of TTT items
        inference_data: Dictionary of inference data
        
    Returns:
        dict: Dictionary containing various statistics
    """
    stats = {}
    
    # Original task statistics
    input_sizes = []
    output_sizes = []
    train_pair_counts = []
    test_pair_counts = []
    color_frequencies = collections.defaultdict(int)
    
    for task_key, task in task_data.items():
        train_examples = task.get('train', [])
        test_examples = task.get('test', [])
        
        train_pair_counts.append(len(train_examples))
        test_pair_counts.append(len(test_examples))
        
        # Analyze input/output grid sizes and colors
        for example in train_examples + test_examples:
            if 'input' in example:
                input_grid = example['input']
                input_sizes.append((len(input_grid), len(input_grid[0]) if input_grid else 0))
                # Count colors in input
                for row in input_grid:
                    for cell in row:
                        color_frequencies[cell] += 1
            
            if 'output' in example:
                output_grid = example['output']
                output_sizes.append((len(output_grid), len(output_grid[0]) if output_grid else 0))
                # Count colors in output
                for row in output_grid:
                    for cell in row:
                        color_frequencies[cell] += 1
    
    # TTT augmentation statistics
    ttt_augmentation_counts = collections.defaultdict(int)
    if ttt_items and isinstance(ttt_items[0], dict):
        for item in ttt_items:
            aug_info = item.get('augmentation', {})
            aug_type = aug_info.get('type', 'unknown')
            ttt_augmentation_counts[aug_type] += 1
    
    # Geometric transformation statistics from inference data
    geom_transform_counts = collections.defaultdict(int)
    for task_key, task_info in inference_data.items():
        decoders = task_info.get('decs', [])
        for decoder in decoders:
            # Extract transformation info from decoder string
            decoder_str = str(decoder)
            for func_name in GEOM_FUNCTION_NAMES.values():
                if func_name in decoder_str:
                    geom_transform_counts[func_name] += 1
    
    stats = {
        'total_tasks': len(task_data),
        'total_ttt_items': len(ttt_items),
        'total_inference_items': sum(len(task_info.get('tasks', [])) for task_info in inference_data.values()),
        
        'input_sizes': input_sizes,
        'output_sizes': output_sizes,
        'train_pair_counts': train_pair_counts,
        'test_pair_counts': test_pair_counts,
        'color_frequencies': dict(color_frequencies),
        'ttt_augmentation_counts': dict(ttt_augmentation_counts),
        'geom_transform_counts': dict(geom_transform_counts),
        
        # Summary statistics
        'avg_train_pairs': np.mean(train_pair_counts) if train_pair_counts else 0,
        'avg_test_pairs': np.mean(test_pair_counts) if test_pair_counts else 0,
        'avg_input_area': np.mean([h*w for h, w in input_sizes]) if input_sizes else 0,
        'avg_output_area': np.mean([h*w for h, w in output_sizes]) if output_sizes else 0,
        'unique_colors': len(color_frequencies),
        'total_transformations': sum(geom_transform_counts.values())
    }
    
    return stats


def create_comparison_visualization(original_task, augmented_nlp, aug_info, title, output_dir, filename):
    """
    Create a side-by-side comparison of original task vs augmented version.
    
    Args:
        original_task: Original task dictionary
        augmented_nlp: Augmented NLP string
        aug_info: Augmentation metadata
        title: Title for the visualization
        output_dir: Directory to save the image
        filename: Output filename
        
    Returns:
        matplotlib.figure.Figure or None
    """
    try:
        from src.modules.grid_utils import makeprompt
        
        # Create a 2x1 subplot layout
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left side: Original task
        original_nlp = makeprompt(original_task)
        train_inputs_orig, train_outputs_orig, test_inputs_orig, test_outputs_orig = convert_nlp_arc_string_to_arc_arrays(original_nlp)
        
        if train_inputs_orig and train_outputs_orig:
            # Plot original task with limited pairs
            orig_fig = plot_riddle_two_rows(train_inputs_orig, train_outputs_orig, test_inputs_orig, test_outputs_orig, 
                                          gridlines=True, max_train_pairs=6, return_base64=False)
            if orig_fig:
                # Copy the original figure content to our subplot
                ax1.text(0.5, 0.5, "Original Task\n(See individual image)", 
                        ha='center', va='center', fontsize=12, transform=ax1.transAxes)
                ax1.set_title("Original Task", fontsize=14, fontweight='bold')
                plt.close(orig_fig)  # Close the temporary figure
        
        # Right side: Augmented task  
        train_inputs_aug, train_outputs_aug, test_inputs_aug, test_outputs_aug = convert_nlp_arc_string_to_arc_arrays(augmented_nlp)
        
        if train_inputs_aug and train_outputs_aug:
            aug_fig = plot_riddle_two_rows(train_inputs_aug, train_outputs_aug, test_inputs_aug, test_outputs_aug, 
                                         gridlines=True, max_train_pairs=6, return_base64=False)
            if aug_fig:
                ax2.text(0.5, 0.5, "Augmented Task\n(See individual image)", 
                        ha='center', va='center', fontsize=12, transform=ax2.transAxes)
                ax2.set_title(f"Augmented: {aug_info.get('type', 'unknown')}", fontsize=14, fontweight='bold')
                plt.close(aug_fig)  # Close the temporary figure
        
        # Remove axes for cleaner look
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax2.set_xticks([])
        ax2.set_yticks([])
        
        # Overall title
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Add augmentation details
        aug_details = f"Type: {aug_info.get('type', 'unknown')}"
        if aug_info.get('method'):
            aug_details += f"\nMethod: {aug_info.get('method')}"
        if aug_info.get('num_combined'):
            aug_details += f"\nTasks combined: {aug_info.get('num_combined')}"
        
        fig.text(0.5, 0.02, aug_details, ha='center', fontsize=10, style='italic')
        
        plt.tight_layout()
        plot_file = os.path.join(output_dir, filename)
        fig.savefig(plot_file, dpi=120, bbox_inches='tight')
        
        return fig
        
    except Exception as e:
        print(f"Error creating comparison visualization: {e}")
        return None


def generate_statistics_plots(stats, output_dir="dataset_visualizations"):
    """
    Generate histogram plots for dataset statistics.
    
    Args:
        stats: Dictionary of statistics from compute_dataset_statistics
        output_dir: Directory to save plot images
        
    Returns:
        list: List of (filename, title) tuples for generated plots
    """
    os.makedirs(output_dir, exist_ok=True)
    plot_files = []
    
    # Set style for smaller plots
    plt.style.use('default')
    
    # Input/Output board sizes histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Input sizes
    input_areas = [h*w for h, w in stats['input_sizes']]
    ax1.hist(input_areas, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Grid Area (height × width)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Input Grid Sizes')
    ax1.grid(True, alpha=0.3)
    
    # Output sizes  
    output_areas = [h*w for h, w in stats['output_sizes']]
    ax2.hist(output_areas, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.set_xlabel('Grid Area (height × width)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Output Grid Sizes')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, "grid_sizes_histogram.png")
    fig.savefig(plot_file, dpi=120, bbox_inches='tight')
    plt.close(fig)
    plot_files.append(("grid_sizes_histogram.png", "Grid Sizes Distribution"))
    
    # Train/Test pairs histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    ax1.hist(stats['train_pair_counts'], bins=range(max(stats['train_pair_counts'])+2), 
             alpha=0.7, color='lightgreen', edgecolor='black')
    ax1.set_xlabel('Number of Training Pairs')
    ax1.set_ylabel('Number of Tasks')
    ax1.set_title('Training Pairs per Task')
    ax1.grid(True, alpha=0.3)
    
    ax2.hist(stats['test_pair_counts'], bins=range(max(stats['test_pair_counts'])+2),
             alpha=0.7, color='orange', edgecolor='black')
    ax2.set_xlabel('Number of Test Pairs')
    ax2.set_ylabel('Number of Tasks')
    ax2.set_title('Test Pairs per Task')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, "train_test_pairs_histogram.png")
    fig.savefig(plot_file, dpi=120, bbox_inches='tight')
    plt.close(fig)
    plot_files.append(("train_test_pairs_histogram.png", "Train/Test Pairs Distribution"))
    
    # Color frequency plot
    if stats['color_frequencies']:
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = sorted(stats['color_frequencies'].keys())
        frequencies = [stats['color_frequencies'][c] for c in colors]
        
        bars = ax.bar(colors, frequencies, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Color ID')
        ax.set_ylabel('Frequency')
        ax.set_title('Color Frequency Distribution')
        ax.grid(True, alpha=0.3)
        
        # Color the bars according to ARC color scheme if possible
        arc_colors = ['black', 'blue', 'red', 'green', 'yellow', 'gray', 'magenta', 'orange', 'lightblue', 'brown']
        for i, bar in enumerate(bars):
            if i < len(arc_colors):
                bar.set_color(arc_colors[i])
        
        plt.tight_layout()
        plot_file = os.path.join(output_dir, "color_frequency_histogram.png")
        fig.savefig(plot_file, dpi=120, bbox_inches='tight')
        plt.close(fig)
        plot_files.append(("color_frequency_histogram.png", "Color Frequency Distribution"))
    
    # Geometric transformations frequency plot
    if stats['geom_transform_counts']:
        fig, ax = plt.subplots(figsize=(10, 4))
        transforms = list(stats['geom_transform_counts'].keys())
        counts = list(stats['geom_transform_counts'].values())
        
        bars = ax.bar(transforms, counts, alpha=0.7, color='mediumpurple', edgecolor='black')
        ax.set_xlabel('Transformation Type')
        ax.set_ylabel('Frequency')
        ax.set_title('Geometric Transformation Usage')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plot_file = os.path.join(output_dir, "geometric_transforms_histogram.png")
        fig.savefig(plot_file, dpi=120, bbox_inches='tight')
        plt.close(fig)
        plot_files.append(("geometric_transforms_histogram.png", "Geometric Transformations Usage"))
    
    return plot_files


def visualize_datasets(ttt_items, inference_data, num_plots=10, output_dir="dataset_visualizations", plots_per_aug=None, task_data=None):
    """
    Generate visualizations for TTT and Inference datasets.
    
    Args:
        ttt_items: List of TTT items (can be tuples or dicts)
        inference_data: Dictionary of inference data  
        num_plots: Number of items to visualize (total)
        output_dir: Directory to save plot images
        plots_per_aug: Number of items per augmentation type (None = use num_plots total)
        task_data: Original task data for reference comparisons
        
    Returns:
        tuple: (ttt_plot_files, inference_plot_files)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    ttt_plot_files = []
    inference_plot_files = []
    
    # Determine which TTT items to visualize
    if plots_per_aug is not None and ttt_items and isinstance(ttt_items[0], dict):
        # Group TTT items by augmentation type
        aug_groups = {}
        for item in ttt_items:
            aug_type = item.get('augmentation', {}).get('type', 'unknown')
            if aug_type not in aug_groups:
                aug_groups[aug_type] = []
            aug_groups[aug_type].append(item)
        
        # Select items per augmentation type
        selected_items = []
        for aug_type, items in aug_groups.items():
            selected_items.extend(items[:plots_per_aug])
        
        print(f"🎨 Generating {len(selected_items)} TTT visualizations ({plots_per_aug} per aug type: {list(aug_groups.keys())})...")
    else:
        selected_items = ttt_items[:num_plots]
        print(f"🎨 Generating {len(selected_items)} TTT visualizations...")
    
    # Visualize selected TTT items
    for i, item in enumerate(selected_items):
        try:
            # Handle both dict and tuple formats
            if isinstance(item, dict):
                prompt = item['prompt']
                correct_answer = item['target']
                aug_info = item.get('augmentation', {})
                task_key = item.get('task_key', 'unknown')
                aug_type = aug_info.get('type', 'unknown')
                title_suffix = f" (Aug: {aug_type})"
            else:
                # Legacy tuple format
                prompt, correct_answer = item
                aug_info = {}
                task_key = 'unknown'
                aug_type = 'unknown'
                title_suffix = ""
            
            # Combine prompt and correct_answer to form the complete NLP string
            nlp_string = prompt + correct_answer
            
            # Generate augmented visualization showing ALL training pairs
            fig = visualize_nlp_riddle_two_rows(
                nlp_string, 
                title=f"TTT Item {i}{title_suffix}: {nlp_string[:50]}...",
                max_train_pairs=None  # Show ALL training pairs without limit
            )
            
            if fig:
                plot_file = os.path.join(output_dir, f"ttt_item_{i:03d}.png")
                fig.savefig(plot_file, dpi=120, bbox_inches='tight')  # Reduced DPI for smaller files
                plt.close(fig)
                
                # Generate original task reference if we have task data
                original_file = None
                if task_data and task_key != 'unknown' and task_key in task_data:
                    try:
                        original_task = task_data[task_key]
                        from src.modules.grid_utils import makeprompt
                        original_nlp = makeprompt(original_task)
                        
                        orig_fig = visualize_nlp_riddle_two_rows(
                            original_nlp,
                            title=f"Original Task {task_key}",
                            max_train_pairs=None  # Show ALL training pairs in original too
                        )
                        
                        if orig_fig:
                            original_file = f"ttt_original_{i:03d}.png"
                            orig_plot_file = os.path.join(output_dir, original_file)
                            orig_fig.savefig(orig_plot_file, dpi=120, bbox_inches='tight')
                            plt.close(orig_fig)
                            print(f"   ✅ Saved original reference for TTT item {i}")
                    except Exception as e:
                        print(f"   ⚠️  Could not create original reference for TTT item {i}: {e}")
                
                ttt_plot_files.append((f"ttt_item_{i:03d}.png", f"TTT Item {i}{title_suffix}", nlp_string, aug_info, original_file))
                print(f"   ✅ Saved TTT item {i}")
            else:
                print(f"   ❌ Failed to visualize TTT item {i}")
                
        except Exception as e:
            print(f"   ❌ Error visualizing TTT item {i}: {e}")
    
    print(f"🎨 Generating {num_plots} Inference visualizations...")
    
    # Visualize Inference items
    count = 0
    for task_key, task_info in inference_data.items():
        if count >= num_plots:
            break
            
        tasks = task_info.get('tasks', [])
        decoders = task_info.get('decs', [])
        
        for aug_idx, (task, decoder) in enumerate(zip(tasks, decoders)):
            if count >= num_plots:
                break
                
            try:
                from src.modules.grid_utils import makeprompt
                prompt = makeprompt(task)
                
                # Generate augmented visualization showing ALL training pairs
                fig = visualize_nlp_riddle_two_rows(
                    prompt,
                    title=f"Inference {task_key}_aug_{aug_idx}",
                    max_train_pairs=None  # Show ALL training pairs without limit
                )
                
                if fig:
                    plot_file = os.path.join(output_dir, f"inference_item_{count:03d}.png")
                    fig.savefig(plot_file, dpi=120, bbox_inches='tight')  # Reduced DPI for smaller files
                    plt.close(fig)
                    
                    # Generate original task reference if we have task data
                    original_file = None
                    if task_data and task_key in task_data:
                        try:
                            original_task = task_data[task_key]
                            original_nlp = makeprompt(original_task)
                            
                            orig_fig = visualize_nlp_riddle_two_rows(
                                original_nlp,
                                title=f"Original Task {task_key}",
                                max_train_pairs=None  # Show ALL training pairs in original too
                            )
                            
                            if orig_fig:
                                original_file = f"inf_original_{count:03d}.png"
                                orig_plot_file = os.path.join(output_dir, original_file)
                                orig_fig.savefig(orig_plot_file, dpi=120, bbox_inches='tight')
                                plt.close(orig_fig)
                                print(f"   ✅ Saved original reference for Inference item {count}")
                        except Exception as e:
                            print(f"   ⚠️  Could not create original reference for Inference item {count}: {e}")
                    
                    inference_plot_files.append((
                        f"inference_item_{count:03d}.png", 
                        f"Inference {task_key}_aug_{aug_idx}",
                        prompt,
                        str(decoder),
                        original_file
                    ))
                    print(f"   ✅ Saved Inference item {count}")
                    count += 1
                else:
                    print(f"   ❌ Failed to visualize {task_key}_aug_{aug_idx}")
                    
            except Exception as e:
                print(f"   ❌ Error visualizing {task_key}_aug_{aug_idx}: {e}")
    
    return ttt_plot_files, inference_plot_files


def format_aug_details(aug_info):
    """Format augmentation details for HTML display."""
    if not aug_info:
        return ""
    
    details = []
    
    # Geometric transformation info
    if 'geom_name' in aug_info:
        details.append(f"Geometric: {aug_info['geom_name']}")
    
    # Color mapping info
    if 'colmap_inv' in aug_info:
        colmap = aug_info['colmap_inv']
        if isinstance(colmap, dict) and len(colmap) <= 10:
            colmap_str = ', '.join([f"{k}→{v}" for k, v in sorted(colmap.items())])
            details.append(f"Color map: {colmap_str}")
        else:
            details.append(f"Color map: {len(colmap)} mappings")
    
    return "<br>".join(details)


def generate_html_report(ttt_plot_files, inference_plot_files, stats_plot_files, stats, output_dir="dataset_visualizations"):
    """
    Generate an HTML report with all visualizations and statistics.
    
    Args:
        ttt_plot_files: List of TTT plot file info
        inference_plot_files: List of Inference plot file info
        stats_plot_files: List of statistics plot file info
        stats: Dictionary of dataset statistics
        output_dir: Directory containing the plots
        
    Returns:
        str: Path to the generated HTML file
    """
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ARC Dataset Visualizations</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: #2E7D32;
            margin: 0;
            font-size: 2.5em;
        }}
        .navigation {{
            position: sticky;
            top: 20px;
            background: white;
            padding: 15px;
            border: 2px solid #4CAF50;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}
        .navigation a {{
            color: #4CAF50;
            text-decoration: none;
            margin-right: 15px;
            font-weight: bold;
        }}
        .navigation a:hover {{
            text-decoration: underline;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .stats-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .stats-card h3 {{
            margin: 0 0 15px 0;
            font-size: 1.3em;
            border-bottom: 2px solid rgba(255, 255, 255, 0.3);
            padding-bottom: 10px;
        }}
        .stats-card .metric {{
            display: flex;
            justify-content: space-between;
            margin: 8px 0;
            font-size: 1.0em;
        }}
        .stats-card .metric .value {{
            font-weight: bold;
        }}
        .section {{
            margin: 30px 0;
            padding: 20px;
            background: #f8f9fa;
            border-left: 5px solid #4CAF50;
            border-radius: 0 10px 10px 0;
        }}
        .item-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .item-card {{
            background: white;
            border: 2px solid #ddd;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s ease;
        }}
        .item-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2);
        }}
        .item-header {{
            background: linear-gradient(135deg, #74b9ff, #0984e3);
            color: white;
            padding: 12px;
            font-weight: bold;
            font-size: 1.0em;
        }}
        .item-content {{
            padding: 15px;
        }}
        .item-image {{
            text-align: center;
            margin-bottom: 10px;
        }}
        .item-image img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
            cursor: pointer;
        }}
        .item-details {{
            background: #f8f9fa;
            padding: 10px;
            border-radius: 5px;
            font-family: monospace;
            font-size: 0.8em;
            max-height: 150px;
            overflow-y: auto;
        }}
        .augmentation-info {{
            background: #e8f4f8;
            padding: 8px;
            border-radius: 5px;
            font-family: sans-serif;
            font-size: 0.8em;
            margin-top: 5px;
            border-left: 3px solid #007acc;
        }}
        .ttt-header {{
            background: linear-gradient(135deg, #00b894, #55a3ff);
        }}
        .inference-header {{
            background: linear-gradient(135deg, #fd79a8, #fdcb6e);
        }}
        .stats-header {{
            background: linear-gradient(135deg, #a29bfe, #fd79a8);
        }}
        .decoder-info {{
            margin-top: 8px;
            padding: 8px;
            background: #e8f5e8;
            border-radius: 5px;
            font-size: 0.8em;
        }}
        .stats-plots-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 25px;
            margin-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 ARC Dataset Visualizations</h1>
            <p>TTT (Test-Time Training) and Inference Dataset Generation Results</p>
        </div>
        
        <div class="navigation">
            <a href="#stats-section">📊 Dataset Statistics</a>
            <a href="#ttt-section">🎯 TTT Dataset ({len(ttt_plot_files)} items)</a>
            <a href="#inference-section">🔄 Inference Dataset ({len(inference_plot_files)} items)</a>
        </div>
        
        <div id="stats-section" class="stats-grid">
            <div class="stats-card">
                <h3>📊 Dataset Overview</h3>
                <div class="metric">
                    <span class="label">Total tasks:</span>
                    <span class="value">{stats['total_tasks']}</span>
                </div>
                <div class="metric">
                    <span class="label">TTT items generated:</span>
                    <span class="value">{stats['total_ttt_items']}</span>
                </div>
                <div class="metric">
                    <span class="label">Inference items:</span>
                    <span class="value">{stats['total_inference_items']}</span>
                </div>
                <div class="metric">
                    <span class="label">Unique colors:</span>
                    <span class="value">{stats['unique_colors']}</span>
                </div>
            </div>
            
            <div class="stats-card">
                <h3>📏 Task Complexity</h3>
                <div class="metric">
                    <span class="label">Avg train pairs/task:</span>
                    <span class="value">{stats['avg_train_pairs']:.1f}</span>
                </div>
                <div class="metric">
                    <span class="label">Avg test pairs/task:</span>
                    <span class="value">{stats['avg_test_pairs']:.1f}</span>
                </div>
                <div class="metric">
                    <span class="label">Avg input area:</span>
                    <span class="value">{stats['avg_input_area']:.1f}</span>
                </div>
                <div class="metric">
                    <span class="label">Avg output area:</span>
                    <span class="value">{stats['avg_output_area']:.1f}</span>
                </div>
            </div>
            
            <div class="stats-card">
                <h3>🔄 Transformations</h3>
                <div class="metric">
                    <span class="label">Total transformations:</span>
                    <span class="value">{stats['total_transformations']}</span>
                </div>"""
    
    # Add top 3 most common transformations
    if stats['geom_transform_counts']:
        sorted_transforms = sorted(stats['geom_transform_counts'].items(), key=lambda x: x[1], reverse=True)
        for i, (transform, count) in enumerate(sorted_transforms[:3]):
            html_content += f"""
                <div class="metric">
                    <span class="label">{transform}:</span>
                    <span class="value">{count}</span>
                </div>"""
    
    html_content += """
            </div>"""
    
    # Add TTT Augmentations card if TTT augmentation data exists
    if stats['ttt_augmentation_counts']:
        total_ttt_augs = sum(stats['ttt_augmentation_counts'].values())
        html_content += f"""
            <div class="stats-card">
                <h3>🎯 TTT Augmentations</h3>
                <div class="metric">
                    <span class="label">Total TTT augmentations:</span>
                    <span class="value">{total_ttt_augs}</span>
                </div>"""
        
        # Add top 3 most common TTT augmentation types
        sorted_ttt_augs = sorted(stats['ttt_augmentation_counts'].items(), key=lambda x: x[1], reverse=True)
        for aug_type, count in sorted_ttt_augs[:3]:
            html_content += f"""
                <div class="metric">
                    <span class="label">{aug_type}:</span>
                    <span class="value">{count}</span>
                </div>"""
        
        html_content += """
            </div>"""
    
    html_content += """
        </div>
        
        <div id="stats-plots" class="section">
            <h2>📊 Dataset Statistics</h2>
            <p>Statistical analysis of grid sizes, task complexity, colors, and transformations used.</p>
            
            <div class="stats-plots-grid">
"""
    
    # Add statistics plots
    for filename, title in stats_plot_files:
        html_content += f"""
                <div class="item-card">
                    <div class="item-header stats-header">{title}</div>
                    <div class="item-content">
                        <div class="item-image">
                            <img src="{filename}" alt="{title}" onclick="window.open('{filename}', '_blank')">
                        </div>
                    </div>
                </div>
"""
    
    html_content += """
            </div>
        </div>
        
        <div id="ttt-section" class="section">
            <h2>🎯 TTT (Test-Time Training) Dataset</h2>
            <p>These items are used for meta-learning - teaching the model to infer transformation rules from examples.</p>
            
            <div class="item-grid">
"""
    
    # Add TTT items
    for item_data in ttt_plot_files:
        # Handle both old formats and new 5-tuple format with original file
        if len(item_data) >= 5:
            filename, title, nlp_string, aug_info, original_file = item_data[:5]
        elif len(item_data) >= 4:
            filename, title, nlp_string, aug_info = item_data[:4]
            original_file = None
        else:
            filename, title, nlp_string = item_data
            aug_info = {}
            original_file = None
        
        # Truncate long strings for display
        display_string = nlp_string[:200] + "..." if len(nlp_string) > 200 else nlp_string
        
        # Format augmentation info with verification details
        aug_display = ""
        if aug_info:
            aug_type = aug_info.get('type', 'unknown')
            aug_details = format_aug_details(aug_info)
            
            # Add decoder information for verification (similar to inference display)
            decoder_info = ""
            if 'decoder' in aug_info:
                decoder_str = str(aug_info['decoder'])[:150] + "..." if len(str(aug_info['decoder'])) > 150 else str(aug_info['decoder'])
                decoder_info = f"<br>Decoder: {decoder_str}"
            elif 'geom_name' in aug_info:
                decoder_info = f"<br>Geometric transform: {aug_info.get('geom_name', 'unknown')}"
            elif 'colmap_inv' in aug_info:
                colmap = aug_info.get('colmap_inv', {})
                decoder_info = f"<br>Color mappings: {len(colmap)} mappings"
            
            # Extract task key from the title or try to get it from augmentation info
            task_key_info = ""
            # Try to extract from title which typically contains "TTT Item {i}(Aug: {aug_type}): {nlp_string[:50]}..."
            if "TTT Item" in title:
                # Look for patterns that might contain task key info
                pass  # For now, just skip task key display since it's not essential
            
            aug_display = f"""
                        <div class="augmentation-info">
                            <strong>Augmentation Details:</strong><br>
                            Type: {aug_type}<br>
                            {aug_details}{decoder_info}{task_key_info}
                        </div>"""
        
        # Add inline original task display if available
        original_display = ""
        if original_file:
            original_display = f"""
                        <div style="margin-top: 15px; border-top: 2px solid #ddd; padding-top: 15px;">
                            <div style="text-align: center; font-weight: bold; color: #28a745; margin-bottom: 10px;">📋 Original Task Reference</div>
                            <div class="item-image">
                                <img src="{original_file}" alt="Original Task" onclick="window.open('{original_file}', '_blank')" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px;">
                            </div>
                        </div>"""
        
        html_content += f"""
                <div class="item-card">
                    <div class="item-header ttt-header">{title}</div>
                    <div class="item-content">
                        <div class="item-image">
                            <img src="{filename}" alt="{title}" onclick="window.open('{filename}', '_blank')">
                        </div>
                        <div class="item-details">
                            <strong>NLP String:</strong><br>
                            {display_string}
                        </div>{aug_display}{original_display}
                    </div>
                </div>
"""
    
    html_content += """
            </div>
        </div>
        
        <div id="inference-section" class="section">
            <h2>🔄 Inference Dataset</h2>
            <p>These items are augmented variations of original tasks used for inference-time diversity.</p>
            
            <div class="item-grid">
"""
    
    # Add Inference items
    for item_data in inference_plot_files:
        # Handle both old and new formats with original file
        if len(item_data) >= 5:
            filename, title, prompt, decoder, original_file = item_data[:5]
        else:
            filename, title, prompt, decoder = item_data[:4]
            original_file = None
            
        # Truncate long strings for display
        display_prompt = prompt[:200] + "..." if len(prompt) > 200 else prompt
        display_decoder = decoder[:100] + "..." if len(decoder) > 100 else decoder
        
        # Add inline original task display if available
        original_display = ""
        if original_file:
            original_display = f"""
                        <div style="margin-top: 15px; border-top: 2px solid #ddd; padding-top: 15px;">
                            <div style="text-align: center; font-weight: bold; color: #28a745; margin-bottom: 10px;">📋 Original Task Reference</div>
                            <div class="item-image">
                                <img src="{original_file}" alt="Original Task" onclick="window.open('{original_file}', '_blank')" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px;">
                            </div>
                        </div>"""
        
        html_content += f"""
                <div class="item-card">
                    <div class="item-header inference-header">{title}</div>
                    <div class="item-content">
                        <div class="item-image">
                            <img src="{filename}" alt="{title}" onclick="window.open('{filename}', '_blank')">
                        </div>
                        <div class="item-details">
                            <strong>Prompt:</strong><br>
                            {display_prompt}
                        </div>
                        <div class="decoder-info">
                            <strong>Decoder:</strong><br>
                            {display_decoder}
                        </div>{original_display}
                    </div>
                </div>
"""
    
    html_content += """
            </div>
        </div>
        
        <div class="section">
            <p style="text-align: center; color: #666; font-size: 0.9em;">
                Generated by ARC Prize 2025 Enhanced Dataset Visualization<br>
                Click on any image to view it in full size
            </p>
        </div>
    </div>
</body>
</html>
"""
    
    # Save HTML file
    html_path = os.path.join(output_dir, "dataset_visualizations.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"📄 HTML report generated: {os.path.abspath(html_path)}")
    return html_path


def start_web_server(output_dir, port=8000):
    """
    Start a simple HTTP server to serve the visualizations.
    
    Args:
        output_dir: Directory containing the HTML and image files
        port: Port number for the web server
    """
    # Get absolute path to avoid directory confusion
    output_dir = os.path.abspath(output_dir)
    
    class QuietHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=output_dir, **kwargs)
            
        def log_message(self, format, *args):
            # Suppress default logging
            pass
    
    try:
        with socketserver.TCPServer(("", port), QuietHTTPRequestHandler) as httpd:
            print(f"🌐 Starting web server at http://localhost:{port}")
            print(f"📁 Serving files from: {output_dir}")
            print("💡 Press Ctrl+C to stop the server")
            
            # Open browser after a short delay
            def open_browser():
                time.sleep(1)
                webbrowser.open(f"http://localhost:{port}/dataset_visualizations.html")
            
            browser_thread = threading.Thread(target=open_browser)
            browser_thread.daemon = True
            browser_thread.start()
            
            httpd.serve_forever()
            
    except KeyboardInterrupt:
        print(f"\n🛑 Web server stopped")
    except OSError as e:
        if "Address already in use" in str(e):
            print(f"❌ Port {port} is already in use. Try a different port with --port")
        else:
            print(f"❌ Error starting web server: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate and visualize TTT and Inference datasets with enhanced statistics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.tests.test_dataset_visualization_enhanced
  python -m src.tests.test_dataset_visualization_enhanced --plots 20
  python -m src.tests.test_dataset_visualization_enhanced --plots 5 --port 8080
  python -m src.tests.test_dataset_visualization_enhanced --plots-per-aug 5
  python -m src.tests.test_dataset_visualization_enhanced --no-server
        """
    )
    
    parser.add_argument('--plots', type=int, default=10, 
                       help='Number of items to visualize (default: 10)')
    parser.add_argument('--plots-per-aug', type=int, default=None,
                       help='Number of items per augmentation type to visualize (default: None - use --plots total)')
    parser.add_argument('--port', type=int, default=8000,
                       help='Port for web server (default: 8000)')
    parser.add_argument('--no-server', action='store_true',
                       help='Generate files but do not start web server')
    
    args = parser.parse_args()
    
    print("🧪 ARC Enhanced Dataset Visualization Test")
    print("=" * 50)
    
    # Generate datasets
    ttt_items, inference_data, task_data = generate_datasets(
        num_ttt_items=args.plots * 2,  # Generate more items to have variety
        num_inference_items=args.plots * 2
    )
    
    if not ttt_items or not inference_data or not task_data:
        print("❌ Failed to generate datasets")
        return
    
    output_dir = "dataset_visualizations"
    
    # Compute statistics
    print("📊 Computing dataset statistics...")
    stats = compute_dataset_statistics(task_data, ttt_items, inference_data)
    
    # Generate statistics plots
    print("📈 Generating statistics plots...")
    stats_plot_files = generate_statistics_plots(stats, output_dir)
    
    # Generate visualizations
    print("🎨 Generating dataset visualizations...")
    ttt_plots, inference_plots = visualize_datasets(
        ttt_items, inference_data, args.plots, output_dir, args.plots_per_aug, task_data
    )
    
    # Generate HTML report
    html_path = generate_html_report(ttt_plots, inference_plots, stats_plot_files, stats, output_dir)
    
    if args.no_server:
        print(f"\n✅ Visualizations complete!")
        print(f"📄 Open the HTML report in your browser: file://{os.path.abspath(html_path)}")
    else:
        # Start web server
        start_web_server(output_dir, args.port)


if __name__ == "__main__":
    main()