#!/usr/bin/env python3
"""
Generate visual inspection HTML report for TTRL datasets.
Shows correct vs incorrect answer pairs for DPO training data.
"""
import os
import sys
import pandas as pd
import json
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from datetime import datetime
import glob

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def parse_arc_format(text: str) -> Optional[List[List[int]]]:
    """
    Parse ARC format grid from text like '224 15 14 287 22228788888888 22228788888888 ...'
    The first few numbers are metadata, actual grid starts after numeric codes.
    """
    if not text or not text.strip():
        return None
        
    try:
        # Split by spaces to get individual numbers
        parts = text.strip().split()
        if not parts:
            return None
            
        # Skip metadata and find where grid data starts
        # Grid data consists of strings of digits (all same length, representing grid rows)
        grid_parts = []
        metadata_end = 0
        
        # Look for the start of grid data - should be strings of digits with consistent lengths
        for i, part in enumerate(parts):
            if len(part) > 1 and part.isdigit():
                # This might be grid data, check if following parts have similar lengths
                potential_grid = parts[i:i+10]  # Look ahead at next 10 items
                if len(potential_grid) > 1:
                    lengths = [len(p) for p in potential_grid[:5] if p.isdigit()]
                    if len(lengths) > 1 and len(set(lengths)) <= 2:  # Allow some variation
                        # Found grid data start
                        grid_parts = [p for p in parts[i:] if p.isdigit() and len(p) > 1]
                        break
        
        if not grid_parts:
            # Fallback: try all parts that look like grid rows
            grid_parts = [p for p in parts if p.isdigit() and len(p) > 1]
            
        if not grid_parts:
            return None
            
        # Convert to grid
        rows = []
        for part in grid_parts:
            try:
                row = [int(digit) for digit in part]
                rows.append(row)
            except ValueError:
                continue  # Skip parts that can't be converted
        
        # Filter rows to have consistent width (take the most common width)
        if rows:
            from collections import Counter
            widths = [len(row) for row in rows]
            most_common_width = Counter(widths).most_common(1)[0][0]
            rows = [row for row in rows if len(row) == most_common_width]
            
        return rows if rows else None
            
    except Exception as e:
        print(f"Error parsing ARC format: {e}")
        print(f"Text preview: {text[:200]}...")
        return None

def plot_grid(ax, grid: List[List[int]], title: str = "", highlight_differences: Optional[List[List[int]]] = None):
    """Plot a single ARC grid with ARC color scheme."""
    if grid is None or len(grid) == 0:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=12, color='red')
        ax.set_title(title, fontsize=10, pad=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return
        
    # ARC color palette
    colors = [
        '#000000',  # 0: black
        '#0074D9',  # 1: blue  
        '#FF4136',  # 2: red
        '#2ECC40',  # 3: green
        '#FFDC00',  # 4: yellow
        '#AAAAAA',  # 5: gray
        '#F012BE',  # 6: magenta
        '#FF851B',  # 7: orange
        '#7FDBFF',  # 8: sky blue
        '#870C25',  # 9: brown
    ]
    
    grid = np.array(grid)
    height, width = grid.shape
    
    # Create color map
    cmap = plt.matplotlib.colors.ListedColormap(colors[:10])
    
    # Plot the grid
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=9)
    
    # Add highlight for differences if provided
    if highlight_differences is not None:
        highlight_differences = np.array(highlight_differences)
        for i in range(height):
            for j in range(width):
                if highlight_differences[i, j]:
                    # Add red X overlay on different pixels  
                    ax.plot([j-0.3, j+0.3], [i-0.3, i+0.3], 'r-', linewidth=2, alpha=0.9)
                    ax.plot([j-0.3, j+0.3], [i+0.3, i-0.3], 'r-', linewidth=2, alpha=0.9)
    
    # Set up the plot with gridlines aligned to cell boundaries
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    # Major ticks off (avoid lines through centers)
    ax.set_xticks([])
    ax.set_yticks([])
    # Minor ticks at cell boundaries
    ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
    # Draw grid on minor ticks so lines sit on the sides of pixels
    ax.grid(which='minor', color='#94a3b8', linewidth=0.8, alpha=0.6)
    ax.set_title(title, fontsize=10, pad=10)

def extract_test_input_and_answers(prompt: str, correct_answer: str, incorrect_answer: str = None) -> tuple:
    """
    Extract test input and answers from TTRL format.
    
    Returns:
        (input_grid, correct_output_grid, incorrect_output_grid)
    """
    input_grid = None
    correct_output = None
    incorrect_output = None
    
    try:
        # Parse the test input from prompt (extract tinput1 section)
        if prompt and 'test tinput1 ' in prompt:
            # Extract everything after 'test tinput1 ' until 'toutput1' or end
            test_start = prompt.find('test tinput1 ') + len('test tinput1 ')
            test_end = prompt.find(' toutput1', test_start)
            if test_end == -1:
                test_end = len(prompt)
            
            test_input_text = prompt[test_start:test_end].strip()
            input_grid = parse_arc_format(test_input_text)
        
        # Parse correct answer 
        if correct_answer and correct_answer.strip():
            # Remove any leading/trailing commas or whitespace
            answer_clean = correct_answer.strip().strip(',').strip()
            if answer_clean:
                correct_output = parse_arc_format(answer_clean)
        
        # Parse incorrect answer if provided
        if incorrect_answer and incorrect_answer.strip():
            incorrect_clean = incorrect_answer.strip().strip(',').strip()
            if incorrect_clean:
                incorrect_output = parse_arc_format(incorrect_clean)
                    
    except Exception as e:
        print(f"Error parsing prompt/answer: {e}")
        
    return input_grid, correct_output, incorrect_output

def create_ttrl_inspection_report(ttrl_df: pd.DataFrame, output_path: str, model_name: str = "Unknown"):
    """
    Create HTML inspection report for TTRL dataset.
    
    Args:
        ttrl_df: DataFrame with columns ['prompt', 'correct_answer'] and optionally ['incorrect_answer', 'task_id'] 
        output_path: Path to save HTML file
        model_name: Model name for title
    """
    print(f"Creating TTRL inspection report for {len(ttrl_df)} items...")
    
    # Create plots directory
    plots_dir = os.path.join(os.path.dirname(output_path), 'ttrl_plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Check available columns
    has_task_id = 'task_id' in ttrl_df.columns and ttrl_df['task_id'].notna().any()
    has_incorrect_answers = 'incorrect_answer' in ttrl_df.columns and ttrl_df['incorrect_answer'].notna().any()
    has_original_task_id = 'original_task_id' in ttrl_df.columns and ttrl_df['original_task_id'].notna().any()
    
    # Use appropriate grouping column
    group_col = None
    if has_task_id:
        group_col = 'task_id'
    elif has_original_task_id:
        group_col = 'original_task_id'
    
    print(f"Dataset info: task_id={has_task_id}, incorrect_answers={has_incorrect_answers}, original_task_id={has_original_task_id}")
    
    if group_col:
        # Group by task to see distribution
        task_distribution = ttrl_df[group_col].value_counts().sort_index()
        print(f"Task distribution: {len(task_distribution)} unique tasks")
        
        # Generate plots for first N tasks
        max_tasks_to_plot = min(20, len(task_distribution))
        tasks_to_plot = task_distribution.head(max_tasks_to_plot).index.tolist()
    else:
        # No grouping, process all samples individually
        print(f"No task grouping available, processing {len(ttrl_df)} samples individually")
        tasks_to_plot = [f"item_{i}" for i in range(min(20, len(ttrl_df)))]
    
    task_plots = {}
    
    for task_id in tasks_to_plot:
        if group_col:
            task_samples = ttrl_df[ttrl_df[group_col] == task_id]
        else:
            # Get individual sample
            sample_idx = int(task_id.split('_')[1])
            if sample_idx >= len(ttrl_df):
                continue
            task_samples = ttrl_df.iloc[sample_idx:sample_idx+1]
            
        print(f"Processing {task_id}: {len(task_samples)} samples")
        
        # Determine layout based on data type
        samples_to_show = min(3, len(task_samples))
        
        if has_incorrect_answers:
            # DPO format: Input | Correct | Incorrect
            fig, axes = plt.subplots(samples_to_show, 3, figsize=(15, samples_to_show * 5))
            if samples_to_show == 1:
                axes = axes.reshape(1, 3)
            title_suffix = f"DPO Data - {len(task_samples)} pairs"
        else:
            # Training format: Input | Correct (2x2 layout)
            fig, axes = plt.subplots(2, samples_to_show * 2, figsize=(samples_to_show * 8, 8))
            if samples_to_show == 1:
                axes = axes.reshape(2, 2)
            title_suffix = f"Training Data - {len(task_samples)} samples"
        
        fig.suptitle(f'TTRL {title_suffix} - {task_id}', fontsize=14)
        
        for i, (_, sample) in enumerate(task_samples.head(samples_to_show).iterrows()):
            # Extract grids
            incorrect_answer = sample.get('incorrect_answer', '') if has_incorrect_answers else None
            input_grid, correct_grid, incorrect_grid = extract_test_input_and_answers(
                sample['prompt'], sample['correct_answer'], incorrect_answer
            )
            
            if has_incorrect_answers:
                # DPO layout: 3 columns per sample
                plot_grid(axes[i, 0], input_grid, f'Sample {i+1}: Test Input')
                plot_grid(axes[i, 1], correct_grid, f'Sample {i+1}: Correct Output') 
                plot_grid(axes[i, 2], incorrect_grid, f'Sample {i+1}: Incorrect Output')
            else:
                # Training layout: 2x2 grid
                col_offset = i * 2
                plot_grid(axes[0, col_offset], input_grid, f'Sample {i+1}: Test Input')
                plot_grid(axes[0, col_offset + 1], correct_grid, f'Sample {i+1}: Correct Output')
                plot_grid(axes[1, col_offset], input_grid, f'Sample {i+1}: Test Input (Copy)')
                
                # Placeholder for future beam search results
                axes[1, col_offset + 1].text(0.5, 0.5, 'Future:\\nBeam Search\\nIncorrect Outputs', 
                                           ha='center', va='center', fontsize=12, 
                                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
                axes[1, col_offset + 1].set_xlim(0, 1)
                axes[1, col_offset + 1].set_ylim(0, 1)
                axes[1, col_offset + 1].set_title(f'Sample {i+1}: Incorrect (TBD)')
        
        # Hide unused axes if needed
        if not has_incorrect_answers:
            for i in range(samples_to_show * 2, len(axes[0]) if len(axes.shape) > 1 else 0):
                if i < len(axes[0]):
                    axes[0, i].set_visible(False)
                    axes[1, i].set_visible(False)
        
        # Save plot
        plot_filename = f'ttrl_task_{task_id.replace("/", "_")}.png'
        plot_path = os.path.join(plots_dir, plot_filename)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        task_plots[task_id] = plot_filename
    
    # Generate HTML report
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    dataset_type = "DPO Training" if has_incorrect_answers else "Training"
    
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
    <title>TTRL {dataset_type} Dataset Inspection - {model_name}</title>
    <style>
        :root {{
            color-scheme: dark;
            --bg: #0b0f17;
            --panel: #111827;
            --panel-border: #243244;
            --text: #e5e7eb;
            --muted: #94a3b8;
            --accent: #6366f1;
            --accent-2: #0ea5e9;
            --img-border: #334155;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: var(--text);
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: var(--bg);
        }}
        a {{ color: #93c5fd; text-decoration: none; }}
        a:hover {{ color: #bfdbfe; }}
        .header {{
            background: linear-gradient(135deg, var(--accent-2) 0%, var(--accent) 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
        }}
        .stats-container {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .stat-card {{
            background: var(--panel);
            padding: 20px;
            border-radius: 8px;
            border: 1px solid var(--panel-border);
            text-align: center;
        }}
        .stat-number {{
            font-size: 2.5em;
            font-weight: bold;
            color: var(--accent);
            margin-bottom: 5px;
        }}
        .task-section {{
            background: var(--panel);
            margin-bottom: 30px;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid var(--panel-border);
        }}
        .task-title {{
            font-size: 1.5em;
            color: var(--text);
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--accent);
        }}
        .task-image {{
            text-align: center;
            margin: 20px 0;
        }}
        .task-image img {{
            max-width: 100%;
            height: auto;
            border: 1px solid var(--img-border);
            border-radius: 5px;
            cursor: pointer;
            transition: transform 0.2s;
            background: #0b0f17;
        }}
        .task-image img:hover {{
            transform: scale(1.05);
        }}
        .description {{
            background-color: #0f172a;
            padding: 15px;
            border-radius: 5px;
            margin: 15px 0;
            color: var(--muted);
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding: 20px;
            color: var(--muted);
            border-top: 1px solid var(--panel-border);
        }}
        .dataset-type {{
            background: {'#16a34a' if has_incorrect_answers else '#2563eb'};
            color: white;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.9em;
            display: inline-block;
            margin-left: 10px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🎯 TTRL Dataset Inspection Report</h1>
        <h2>Model: {model_name} <span class="dataset-type">{dataset_type}</span></h2>
        <p>Generated on {timestamp}</p>
    </div>
    
    <div class="stats-container">
        <div class="stat-card">
            <div class="stat-number">{len(ttrl_df)}</div>
            <div>Total Samples</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{len(task_plots)}</div>
            <div>Tasks Visualized</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{'Yes' if has_incorrect_answers else 'No'}</div>
            <div>Incorrect Answers</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{'Yes' if group_col else 'No'}</div>
            <div>Task Grouping</div>
        </div>
    </div>
    
    <div class="description">
        <strong>About this Dataset:</strong> 
        {f"This is a DPO (Direct Preference Optimization) dataset with correct/incorrect answer pairs for TTRL training." if has_incorrect_answers else "This is a training dataset that will be used to generate preference pairs via beam search during TTRL."}
    </div>
"""
    
    # Add task visualizations
    for task_id in tasks_to_plot:
        if group_col:
            task_samples = ttrl_df[ttrl_df[group_col] == task_id]
        else:
            sample_idx = int(task_id.split('_')[1])
            if sample_idx >= len(ttrl_df):
                continue
            task_samples = ttrl_df.iloc[sample_idx:sample_idx+1]
            
        plot_filename = task_plots.get(task_id)
        
        html_content += f"""
    <div class="task-section" id="task-{task_id}">
        <div class="task-title">
            📋 {task_id} 
            <span style="font-size: 0.8em; color: #666;">({len(task_samples)} samples)</span>
        </div>
"""
        
        if plot_filename:
            html_content += f"""
        <div class="task-image">
            <a href="ttrl_plots/{plot_filename}" target="_blank">
                <img src="ttrl_plots/{plot_filename}" alt="TTRL Task {task_id}" 
                     title="Click to view full size">
            </a>
        </div>
"""
        
        description = ""
        if has_incorrect_answers:
            description = f"<strong>DPO Training Pairs:</strong> Shows {len(task_samples)} preference pairs with correct vs incorrect outputs for the same test inputs."
        else:
            description = f"<strong>Training Data:</strong> Shows {len(task_samples)} training examples. Incorrect outputs will be generated via beam search during TTRL."
            
        html_content += f"""
        <div class="description">
            {description}
        </div>
    </div>
"""
    
    # Add footer
    html_content += f"""
    <div class="footer">
        <p>TTRL Dataset Inspection Report | Generated by ARC Prize 2025 Solution</p>
        <p>Dataset type: {dataset_type} | Samples: {len(ttrl_df)} | Tasks visualized: {len(task_plots)}</p>
    </div>
</body>
</html>
"""
    
    # Save HTML file
    with open(output_path, 'w') as f:
        f.write(html_content)
    
    print(f"✅ TTRL inspection report saved to: {output_path}")
    print(f"📊 Visualized {len(task_plots)} tasks with plots in: {plots_dir}")
    
    return output_path

def main():
    """Generate TTRL inspection reports from available datasets"""
    print("TTRL Inspection Report Generator v2")
    
    ttrl_datasets_dir = "ttrl_datasets"
    if not os.path.exists(ttrl_datasets_dir):
        print("ttrl_datasets directory not found")
        return 1
    
    # Find available dataset files
    pattern = os.path.join(ttrl_datasets_dir, "*.csv")
    dataset_files = glob.glob(pattern)
    
    if not dataset_files:
        print("No CSV files found in ttrl_datasets/")
        return 1
    
    # Process DPO files and input files separately
    dpo_files = [f for f in dataset_files if 'dpo' in os.path.basename(f).lower()]
    input_files = [f for f in dataset_files if 'input' in os.path.basename(f).lower() or 'raw' in os.path.basename(f).lower()]
    
    processed_count = 0
    
    # Process DPO files (with correct/incorrect pairs)
    for dpo_file in dpo_files:
        try:
            print(f"\nProcessing DPO dataset: {dpo_file}")
            df = pd.read_csv(dpo_file)
            
            # Extract model name from filename
            filename = os.path.basename(dpo_file)
            model_name = filename.replace('ttrl_dpo_', '').replace('.csv', '').replace('_', '-')
            
            # Create output paths
            output_filename = f"ttrl_inspection_{model_name}.html"
            output_path = os.path.join(ttrl_datasets_dir, output_filename)
            
            create_ttrl_inspection_report(df, output_path, model_name)
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {dpo_file}: {e}")
    
    # Process input files (training data)
    for input_file in input_files:
        try:
            print(f"\nProcessing input dataset: {input_file}")
            df = pd.read_csv(input_file)
            
            # Extract model name from filename
            filename = os.path.basename(input_file)
            model_name = filename.replace('ttrl_input_', '').replace('ttrl_raw_dataset_', '').replace('.csv', '').replace('_', '-')
            
            # Create output paths
            output_filename = f"ttrl_training_inspection_{model_name}.html"
            output_path = os.path.join(ttrl_datasets_dir, output_filename)
            
            create_ttrl_inspection_report(df, output_path, model_name)
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {input_file}: {e}")
    
    print(f"\n✅ Processed {processed_count} dataset files")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
