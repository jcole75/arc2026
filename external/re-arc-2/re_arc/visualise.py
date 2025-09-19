import os
import numpy as np
import matplotlib.pyplot as plt
from .utils import ARC_CMAP

def visualize_samples(data_loader, n_samples=5, save_dir=None):
    """
    Visualize multiple puzzles from the data loader.
    
    Args:
        data_loader: RE-ARC DataLoader instance that returns puzzles with train/test structure
        n_samples: Number of puzzles to visualize
        save_dir: Optional directory to save visualizations
    """
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    for i in range(n_samples):
        puzzle = next(data_loader)
        
        save_path = None
        if save_dir:
            save_path = os.path.join(save_dir, f"puzzle_{i}_task_{puzzle['task_id']}.png")
        
        # Create visualization for this puzzle
        n_train = len(puzzle['train'])
        n_test = len(puzzle['test'])
        
        # Calculate grid layout: 2 rows (input/output), columns for train + test examples
        n_cols = n_train + n_test
        fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))
        
        # Handle case where we only have one column
        if n_cols == 1:
            axes = axes.reshape(2, 1)
        
        col_idx = 0
        
        # Plot training examples
        for train_ex in puzzle['train']:
            # Input grid
            input_grid = np.array(train_ex['input'])
            axes[0, col_idx].imshow(input_grid, cmap=ARC_CMAP, vmin=0, vmax=9)
            add_grid_lines(axes[0, col_idx], input_grid.shape)
            axes[0, col_idx].set_title(f"Train {col_idx + 1} Input")
            axes[0, col_idx].axis('off')
            
            # Output grid
            output_grid = np.array(train_ex['output'])
            axes[1, col_idx].imshow(output_grid, cmap=ARC_CMAP, vmin=0, vmax=9)
            add_grid_lines(axes[1, col_idx], output_grid.shape)
            axes[1, col_idx].set_title(f"Train {col_idx + 1} Output")
            axes[1, col_idx].axis('off')
            
            col_idx += 1
        
        # Plot test examples
        for test_idx, test_ex in enumerate(puzzle['test']):
            # Input grid
            input_grid = np.array(test_ex['input'])
            axes[0, col_idx].imshow(input_grid, cmap=ARC_CMAP, vmin=0, vmax=9)
            add_grid_lines(axes[0, col_idx], input_grid.shape)
            axes[0, col_idx].set_title(f"Test {test_idx + 1} Input")
            axes[0, col_idx].axis('off')
            
            # Output grid
            output_grid = np.array(test_ex['output'])
            axes[1, col_idx].imshow(output_grid, cmap=ARC_CMAP, vmin=0, vmax=9)
            add_grid_lines(axes[1, col_idx], output_grid.shape)
            axes[1, col_idx].set_title(f"Test {test_idx + 1} Output")
            axes[1, col_idx].axis('off')
            
            col_idx += 1
        
        plt.suptitle(f"Task: {puzzle['task_id']} ({n_train} train, {n_test} test)", fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        if save_dir is None:
            plt.show()
        else:
            plt.close()
        

def add_grid_lines(ax, grid_shape):
    """Add gray grid lines to show cell boundaries."""
    height, width = grid_shape
    # Add horizontal lines
    for i in range(height + 1):
        ax.axhline(i - 0.5, color='gray', linewidth=0.5)
    # Add vertical lines  
    for j in range(width + 1):
        ax.axvline(j - 0.5, color='gray', linewidth=0.5)

