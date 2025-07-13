"""
Terminal-based visualization for ARC tasks and grids using ANSI escape codes.
"""
from typing import List, Dict

# ANSI escape codes for background colors, plus a reset code
# We map the 10 ARC colors to the 8 standard terminal background colors.
# The number is also printed, so colors can be reused without ambiguity.
ANSI_COLORS = {
    0: '\x1b[40m',  # Black
    1: '\x1b[44m',  # Blue
    2: '\x1b[41m',  # Red
    3: '\x1b[42m',  # Green
    4: '\x1b[43m',  # Yellow
    5: '\x1b[47m',  # White (for Grey)
    6: '\x1b[45m',  # Magenta (for Pink)
    7: '\x1b[43m',  # Yellow (for Orange)
    8: '\x1b[46m',  # Cyan (for Light Blue)
    9: '\x1b[41m',  # Red (for Maroon)
}
RESET_CODE = '\x1b[0m'

def draw_grid_terminal(grid: List[List[int]], title: str = "") -> str:
    """
    Renders a single ARC grid as a string with ANSI colors for terminal display.

    Args:
        grid (List[List[int]]): The grid to visualize.
        title (str): An optional title to print above the grid.

    Returns:
        A formatted, multi-line string representing the colored grid.
    """
    if not grid or not isinstance(grid, list) or not isinstance(grid[0], list):
        return f"{title}\n[Invalid or Empty Grid]\n"

    header = f"{title}\n" if title else ""
    output_str = ""
    for row in grid:
        for cell in row:
            color = ANSI_COLORS.get(cell, ANSI_COLORS[5])  # Default to white background
            # Use black text for light backgrounds for better readability
            text_color = '\x1b[30m' if cell in [4, 5, 8] else '\x1b[37m'
            output_str += f"{color}{text_color} {cell} {RESET_CODE}"
        output_str += "\n"
    return header + output_str

def visualize_task_terminal(task: Dict, title: str = "ARC Task"):
    """
    Prints a full visualization of an ARC task (train and test pairs) to the terminal.

    Args:
        task (Dict): The ARC task dictionary.
        title (str): An optional title for the entire task visualization.
    """
    print(f"\n--- {title} ---")
    
    # Visualize training examples
    for i, ex in enumerate(task.get('train', [])):
        print(f"\n--- Train Example {i+1} ---")
        print("Input:")
        print(draw_grid_terminal(ex['input']))
        print("Output:")
        print(draw_grid_terminal(ex['output']))

    # Visualize test examples
    for i, ex in enumerate(task.get('test', [])):
        print(f"\n--- Test Example {i+1} ---")
        print("Input:")
        print(draw_grid_terminal(ex['input']))
        if 'output' in ex:  # Handle cases where test output is known
            print("Output:")
            print(draw_grid_terminal(ex['output']))
            
    print("-" * (len(title) + 8))