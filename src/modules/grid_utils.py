"""
Grid utilities module for ARC Prize 2025 solution
Contains grid validation, conversion, and transformation functions
"""

import re
from typing import List, Tuple, Any, Optional
from .config import MAX_GRID_SIZE, MAX_SYMBOLS

def shape(grid: List[List[int]]) -> Tuple[int, int]:
    """Returns (height, width) of a grid."""
    if not isinstance(grid, list) or not grid or not isinstance(grid[0], list):
        return (0, 0)
    return (len(grid), len(grid[0]))

def is_grid(grid: Any) -> bool:
    """Validates if input is a valid ARC grid."""
    try:
        if not isinstance(grid, list) or not grid:
            return False
        if not (0 < len(grid) <= MAX_GRID_SIZE):
            return False
        if not all(isinstance(row, list) for row in grid):
            return False
        first_row_len = len(grid[0])
        if not (0 < first_row_len <= MAX_GRID_SIZE):
            return False
        if not all(len(row) == first_row_len for row in grid):
            return False
        if not all(all(isinstance(x, int) and 0 <= x < MAX_SYMBOLS for x in row) for row in grid):
            return False
        return True
    except Exception:
        return False

def is_valid_prediction(grid: Any) -> bool:
    """Validates if a grid is a valid prediction (not None and not fallback patterns)."""
    if grid is None:
        return False
    if not is_grid(grid):
        return False
    # Exclude common fallback patterns that indicate parsing failures
    if grid == [[0]]:  # Single zero cell fallback
        return False
    if len(grid) == 1 and len(grid[0]) == 1 and grid[0][0] == 0:  # Another form of single zero
        return False
    return True

def grid_to_string(grid: List[List[int]]) -> str:
    """Converts grid to string representation."""
    if not is_grid(grid):
        return ""
    try:
        return ' '.join([''.join(map(str, row)) for row in grid])
    except Exception:
        return ""

def output_prefix(grid: List[List[int]]) -> str:
    """Generates output prefix (size, symbols) for a grid."""
    if not is_grid(grid):
        return "0 0 0 0 "
    try:
        unique_symbols = set()
        for row in grid:
            unique_symbols.update(row)
        symbols_str = ''.join(map(str, sorted(unique_symbols)))
        h, w = shape(grid)
        total_size = w * h + max(0, h - 1)
        return f'{total_size} {h} {w} {symbols_str} '
    except Exception:
        return "0 0 0 0 "

def makeprompt(task: dict) -> str:
    """Generates prompt string for a task."""
    try:
        prompt = 'solve: train'
        train_examples = task.get('train', [])
        if not isinstance(train_examples, list):
            train_examples = []
        
        valid_count = 0
        for idx, ex in enumerate(train_examples):
            if not isinstance(ex, dict) or 'input' not in ex or 'output' not in ex:
                continue
            input_str = grid_to_string(ex['input'])
            output_str = grid_to_string(ex['output'])
            if not input_str or not output_str:
                continue
            valid_count += 1
            prompt += f' input{idx+1} {input_str}'
            prompt += f' output{idx+1} {output_prefix(ex["output"])}{output_str}.'
        
        if valid_count == 0:
            prompt += ' [no_valid_train_examples]'
        
        prompt += ' test'
        test_examples = task.get('test', [])
        if isinstance(test_examples, list) and test_examples:
            test_ex = test_examples[0]
            if isinstance(test_ex, dict) and 'input' in test_ex:
                test_input_str = grid_to_string(test_ex['input'])
                if test_input_str:
                    prompt += f' tinput1 {test_input_str} toutput1 '
                else:
                    prompt += ' tinput1 [invalid_grid] toutput1 '
            else:
                prompt += ' tinput1 [missing_input] toutput1 '
        else:
            prompt += ' tinput1 [no_test_data] toutput1 '
        
        return prompt
    except Exception:
        return "solve: train [prompt_error] test tinput1 [prompt_error] toutput1 "

def output_to_string(output: str) -> str:
    """Extracts grid string from model output."""
    try:
        output = output.replace('\n', ' ').strip()
        if output.startswith("solve:"):
            output_parts = output.split("toutput1", 1)
            if len(output_parts) > 1:
                output = output_parts[-1].strip()
            else:
                pass 
        parts = output.strip().split('.')
        if not parts:
            return ""
        main_part = parts[0].strip()
        space_parts = [p for p in main_part.split(' ') if p]
        if len(space_parts) < 4:
            return ""
        return ' '.join(space_parts[4:])
    except Exception:
        return ""

def output_to_grid(output: str) -> List[List[int]] | None:
    """Converts model output to grid. Returns None for invalid parsing instead of [[0]]."""
    try:
        grid_str = output_to_string(output)
        if not grid_str:
            # Debug: Print why grid_str is empty
            print(f"[DEBUG] Empty grid_str from output: {output[:200]}...")
            return None
        rows = []
        expected_len = -1
        for row_str in grid_str.split(' '):
            if row_str == '':
                continue
            try:
                row = [int(c) for c in row_str]
                if not row:
                    print(f"[DEBUG] Empty row from row_str: '{row_str}'")
                    return None
                if expected_len == -1:
                    expected_len = len(row)
                elif len(row) != expected_len:
                    print(f"[DEBUG] Row length mismatch: expected {expected_len}, got {len(row)} from '{row_str}'")
                    return None
                rows.append(row)
            except ValueError as ve:
                print(f"[DEBUG] ValueError parsing row '{row_str}': {ve}")
                return None
        if not rows:
            print(f"[DEBUG] No rows parsed from grid_str: '{grid_str}'")
            return None
        if not is_grid(rows):
            print(f"[DEBUG] Invalid grid format: shape={len(rows)}x{len(rows[0]) if rows else 0}, sample={rows[0][:5] if rows else 'None'}...")
            return None
        return rows
    except Exception as e:
        print(f"[DEBUG] Exception in output_to_grid: {e}")
        return None

def parse_prediction_to_grid(prediction_text: str) -> Optional[List[List[int]]]:
    """
    Parse prediction text from TPU inference into grid format.
    Handles various output formats from the flax_tpu_inference script.
    """
    try:
        # Clean the prediction text
        prediction_text = prediction_text.strip()
        
        if not prediction_text:
            return None
        
        # Try to parse as grid format (space-separated numbers with rows)
        # Look for patterns like "123 456 789" or multi-line grids
        lines = prediction_text.split('\n')
        grid_rows = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Try to parse line as row of digits
            if re.match(r'^[\d\s]+$', line):
                # Split by spaces and convert to integers
                try:
                    if ' ' in line:
                        # Space-separated format
                        row = [int(x) for x in line.split()]
                    else:
                        # Concatenated digits format
                        row = [int(x) for x in line]
                    
                    if row and all(0 <= x < MAX_SYMBOLS for x in row):
                        grid_rows.append(row)
                except ValueError:
                    continue
        
        # If we couldn't parse as multi-line, try as single string
        if not grid_rows:
            # Try parsing as concatenated digits or space-separated
            if re.match(r'^[\d\s]+$', prediction_text):
                try:
                    if ' ' in prediction_text:
                        # Space-separated format
                        numbers = [int(x) for x in prediction_text.split()]
                    else:
                        # Concatenated digits format
                        numbers = [int(x) for x in prediction_text]
                    
                    # Try to infer grid dimensions
                    # Common square sizes: 1x1, 2x2, 3x3, etc.
                    total_nums = len(numbers)
                    for size in range(1, min(MAX_GRID_SIZE + 1, int(total_nums**0.5) + 2)):
                        if size * size == total_nums:
                            # Square grid
                            grid_rows = []
                            for i in range(size):
                                row = numbers[i*size:(i+1)*size]
                                grid_rows.append(row)
                            break
                    
                    # If not square, try rectangular
                    if not grid_rows and total_nums > 0:
                        # Try common rectangular ratios
                        for height in range(1, min(MAX_GRID_SIZE + 1, total_nums + 1)):
                            if total_nums % height == 0:
                                width = total_nums // height
                                if width <= MAX_GRID_SIZE:
                                    grid_rows = []
                                    for i in range(height):
                                        row = numbers[i*width:(i+1)*width]
                                        grid_rows.append(row)
                                    break
                except ValueError:
                    pass
        
        # Validate the parsed grid
        if grid_rows and is_grid(grid_rows):
            return grid_rows
        
        # Fallback: try using the existing output_to_grid function
        result = output_to_grid(prediction_text)
        if result is not None:
            return result
        
        return None
        
    except Exception as e:
        print(f"Error parsing prediction text '{prediction_text}': {e}")
        return None