"""
Grid utilities module for ARC Prize 2025 solution
Contains grid validation, conversion, and transformation functions
"""

import re
from typing import List, Tuple, Any, Optional
try:
    from .config import MAX_GRID_SIZE, MAX_SYMBOLS, SYMBOL_ENCODING
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import MAX_GRID_SIZE, MAX_SYMBOLS  # type: ignore
    SYMBOL_ENCODING = {'enabled': False, 'scheme': 'letters'}  # type: ignore

try:
    from . import config as _config_module
except ImportError:
    _config_module = None


def _is_debug_enabled() -> bool:
    """Helper that checks runtime debug flags without importing logging globally."""
    if _config_module is None:
        return False
    try:
        return bool(getattr(_config_module, 'DEBUG_MODE', False) or getattr(_config_module, 'VERBOSE_LOGGING', False))
    except Exception:
        return False


def _debug_print(message: str) -> None:
    if _is_debug_enabled():
        print(message)

# ------------------------------------------------------------
# Symbol encoding helpers (digits <-> letters)
# ------------------------------------------------------------

_DIGITS = '0123456789'
_LETTERS = 'abcdefghij'

def _encode_symbol(val: int) -> str:
    if SYMBOL_ENCODING.get('enabled') and SYMBOL_ENCODING.get('scheme') == 'letters':
        if isinstance(val, int) and 0 <= val < 10:
            return _LETTERS[val]
    return str(val)

def decode_symbols_in_text(text: str) -> str:
    """Map letter symbols back to digits in free-form text.
    a->0, b->1, ..., j->9 (case-insensitive). Other chars preserved.
    """
    if not isinstance(text, str):
        text = str(text)
    # Build translation table for both lowercase and uppercase letters
    trans = {}
    for i, ch in enumerate(_LETTERS):
        trans[ord(ch)] = ord(_DIGITS[i])
        trans[ord(ch.upper())] = ord(_DIGITS[i])
    return text.translate(trans)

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
        # Encode symbols (optionally to letters) row-wise without spaces between cells
        return ' '.join([''.join(_encode_symbol(cell) for cell in row) for row in grid])
    except Exception:
        return ""

def format_grid_display(grid: List[List[int]]) -> str:
    """Formats grid for human-readable display with newlines and visual separation."""
    if not is_grid(grid):
        return "INVALID_GRID"
    try:
        # Create visual grid with spaces between digits and newlines between rows
        formatted_rows = []
        for row in grid:
            formatted_row = ' '.join(str(cell) for cell in row)
            formatted_rows.append(formatted_row)
        return '\n'.join(formatted_rows)
    except Exception as e:
        return f"GRID_FORMAT_ERROR: {e}"

def output_prefix(grid):
    outputnums = []
    for r in grid:
        for sym in r:
            if sym not in outputnums:
                outputnums.append(sym)
    # Encode unique symbols as a compact string (optionally letters)
    outputnums = ''.join([_encode_symbol(sym) for sym in outputnums])
    h, w = shape(grid)
    totsiz = w * h + h - 1
    return f'{totsiz} {h} {w} {outputnums} '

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
    original_length = len(output)
    # First decode any letter symbols back to digits for robust parsing
    output = decode_symbols_in_text(output)

    # remove anything non-numeric, non-literal-space, or non-period
    cleaned_output = re.sub(r'[^0-9 .]', '', output)
    cleaned_length = len(cleaned_output)
    
    # take the part of the string before the period
    output_parts = cleaned_output.replace('\\n', ' ').strip().split('.')[0].strip().split(' ')
    valid_parts = [part for part in output_parts if part]
    
    # Skip first 4 parts (size, height, width, symbols)
    grid_parts = valid_parts[4:] if len(valid_parts) > 4 else []
    result = ' '.join(grid_parts)
    
    return result

def output_to_grid(output: str) -> Optional[List[List[int]]]:
    """Converts model output to grid. Returns None for invalid parsing instead of [[0]]."""
    try:
        grid_str = output_to_string(output)
        if not grid_str:
            return None

        parsed_rows_intermediate = []
        # Split grid_str into potential row strings and parse each
        for row_str in grid_str.split(' '):
            if not row_str:  # Skip empty strings that can result from multiple spaces
                continue
            try:
                # Convert character digits in row_str to integers
                row = [int(c) for c in row_str]
                parsed_rows_intermediate.append(row)
            except ValueError as ve:
                # Handle cases where a row_str contains non-digits
                _debug_print(f"[DEBUG] ValueError parsing row string '{row_str}': {ve}")
                return None
        
        if not parsed_rows_intermediate:
            # This means grid_str was non-empty but contained no valid row_str parts
            _debug_print(f"[DEBUG] No valid rows parsed from grid_str: '{grid_str}'")
            return None

        # Determine the maximum length among all successfully parsed rows
        max_len = 0
        for r_val in parsed_rows_intermediate:
            if len(r_val) > max_len:
                max_len = len(r_val)
        
        # If max_len is 0 (e.g., all parsed rows were empty lists),
        # is_grid will later invalidate it, as ARC grids must have width > 0.

        final_rows = []
        for p_row in parsed_rows_intermediate:
            current_len = len(p_row)
            
            if current_len == max_len:
                final_rows.append(p_row)
            elif current_len < max_len:
                # This row is shorter than the longest row and needs padding.
                if not p_row: 
                    # An empty row cannot be padded using its "last character".
                    _debug_print(f"[DEBUG] Cannot pad an initially empty parsed row to meet max_len {max_len}. Original grid_str: '{grid_str}'")
                    return None 
                
                last_char = p_row[-1] # Get the character to use for padding
                # Pad the row by appending the last_char
                padded_row = p_row + [last_char] * (max_len - current_len)
                final_rows.append(padded_row)
                # print(f"[DEBUG] Padded a row from length {current_len} to {max_len} using char '{last_char}'.")
            else: # current_len > max_len
                # This case should not be reached if max_len was correctly found.
                _debug_print(f"[DEBUG] Row length {current_len} is unexpectedly greater than calculated max_len {max_len}. Row: {p_row}. Original grid_str: '{grid_str}'")
                return None
        
        # Validate the fully processed grid.
        if not is_grid(final_rows):
            h_debug = len(final_rows)
            w_debug = len(final_rows[0]) if h_debug > 0 and final_rows[0] is not None else 0
            sample_debug_str = "".join(map(str, final_rows[0][:5])) if h_debug > 0 and final_rows[0] else ("[]" if h_debug > 0 else "N/A")
            _debug_print(f"[DEBUG] Final grid is invalid according to is_grid. Shape after processing: {h_debug}x{w_debug}, sample of first row: '{sample_debug_str}'. Original grid_str: '{grid_str}'")
            return None
            
        return final_rows
        
    except Exception as e:
        # Catch-all for any other unexpected errors.
        _debug_print(f"[DEBUG] Exception in output_to_grid: {e}. Output was: {output[:200]}...")
        return None
