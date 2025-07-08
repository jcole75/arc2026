"""
Geometric transformation module for ARC Prize 2025 solution
Contains grid transformation functions and augmentation utilities

MIGRATION NOTE: The main augmentation functionality has been migrated to 
augmentation_framework.py for better modularity. The functions in this module
now redirect to the new framework for backward compatibility.

For new code, use:
- augmentation_framework.get_n_augs_flexible() instead of get_n_augs()
- augmentation_framework.apply_decoder_description_flexible() for new decoders
"""

import math
from typing import List, Dict, Tuple, Any
from random import choice, randint, sample, seed, shuffle, uniform
from itertools import permutations
try:
    from .grid_utils import is_grid
    from .config import MAX_SYMBOLS, MAX_PERMUTATIONS_TO_SAMPLE, debug_print
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import is_grid
    from config import MAX_SYMBOLS, MAX_PERMUTATIONS_TO_SAMPLE, debug_print

# =============================================================================
# GEOMETRIC TRANSFORMATIONS
# =============================================================================

def identity(grid): return grid
def rot90(grid): return [list(r) for r in zip(*grid[::-1])]
def rot180(grid): return [row[::-1] for row in grid[::-1]]
def rot270(grid): return [list(row[::-1]) for row in zip(*grid[::-1])][::-1]
def hmirror(grid): return grid[::-1]
def vmirror(grid): return [row[::-1] for row in grid]
def dmirror(grid): return [list(row) for row in zip(*grid)]
def cmirror(grid): return [list(row) for row in zip(*(r[::-1] for r in grid[::-1]))]

GEOM_FUNCTIONS = {
    'identity': identity, 'rot90': rot90, 'rot180': rot180, 'rot270': rot270,
    'hmirror': hmirror, 'vmirror': vmirror, 'dmirror': dmirror, 'cmirror': cmirror
}
GEOM_FUNCTION_NAMES = {v: k for k, v in GEOM_FUNCTIONS.items()}

# =============================================================================
# DECODER UTILITIES
# =============================================================================

def apply_decoder_description(grid_to_decode, decoder_desc):
    """Apply decoder description to reverse transformations on a grid."""
    import sys
    import traceback
    from .config import debug_print
    
    if grid_to_decode is None:  # Explicit check for None input
        debug_print(f"apply_decoder_description received None grid. Decoder: {decoder_desc}")
        return [[0]]  # Consistent fallback for invalid input

    # This check is for grids that are structurally lists of lists but fail ARC rules
    if not is_grid(grid_to_decode):
        debug_print(f"apply_decoder_description received an invalid grid structure (pre-decode). Grid: {str(grid_to_decode)[:200]}, Decoder: {decoder_desc}")
        return [[0]]

    # Check if this is a new-style decoder description
    decoder_type = decoder_desc.get('type')
    if decoder_type:
        try:
            from .augmentation_framework import apply_decoder_description_flexible
            return apply_decoder_description_flexible(grid_to_decode, decoder_desc)
        except ImportError:
            debug_print("Could not import flexible decoder, falling back to legacy decoder")
        except Exception as e:
            debug_print(f"Error in flexible decoder: {e}, falling back to legacy decoder")

    try:
        geom_name = decoder_desc.get('geom_name')
        colmap_inv = decoder_desc.get('colmap_inv', {})

        # If decoder info is minimal/missing, return grid as is (if valid) or fallback
        if not geom_name and not colmap_inv:  # If both are missing, no transformation intended
            return grid_to_decode if is_grid(grid_to_decode) else [[0]]
        
        # Handle cases where only one part of the decoder is present
        if not geom_name:  # geom_name missing but colmap_inv might be present
            geom_name = 'identity'  # Assume identity if geom_name is missing but colmap_inv is there
        if not isinstance(colmap_inv, dict):
            colmap_inv = {}  # Default to empty colmap if it's not a dict

        geom_dec_func = GEOM_FUNCTIONS.get(geom_name, identity)

        # Apply color mapping
        grid_color_mapped = [[colmap_inv.get(symbol, symbol) for symbol in r] for r in grid_to_decode]
        
        # Check if color mapping resulted in an invalid grid
        if not is_grid(grid_color_mapped):
            debug_print(f"Grid became invalid after color mapping. Orig: {str(grid_to_decode)[:100]}, Mapped: {str(grid_color_mapped)[:100]}, Colmap: {colmap_inv}")
            return [[0]]

        # Apply geometric transformation
        decoded_grid_geom = geom_dec_func(grid_color_mapped)

        # Final check on the fully decoded grid
        if is_grid(decoded_grid_geom):
            return decoded_grid_geom
        else:
            # This is where the original log indicated failure
            debug_print(f"Grid became invalid after geometric transformation. ColorMapped: {str(grid_color_mapped)[:100]}, GeomDecoded: {str(decoded_grid_geom)[:100]}, GeomFunc: {geom_name}")
            return [[0]]

    except Exception as e:
        debug_print(f"Exception in apply_decoder_description for grid {str(grid_to_decode)[:100]}... and decoder {decoder_desc}: {e}")
        traceback.print_exc(file=sys.stderr)  # Print full traceback to stderr
        return [[0]]

def mix_augms(items1_list, items2_list, expansion_factor, pruning_factor):
    """Mix and augment task/decoder pairs with expansion and pruning."""
    expansion_factor = float(expansion_factor)
    pruning_factor = float(pruning_factor)

    paired_items = list(zip(items1_list, items2_list))
    if len(items1_list) > len(items2_list):
        paired_items += [(t, items2_list[-1]) for t in items1_list[len(items2_list):]]
    elif len(items2_list) > len(items1_list):
        paired_items += [(items1_list[-1], d) for d in items2_list[len(items1_list):]]
    
    initial_paired_len = min(len(items1_list), len(items2_list))
    num_to_expand = 0
    if initial_paired_len > 0:
        num_to_expand = min(int(initial_paired_len * expansion_factor), initial_paired_len)
    
    expanded_duplicates = []
    if num_to_expand > 0 and paired_items:
        expansion_indices = sample(range(initial_paired_len), num_to_expand)
        expanded_duplicates = [paired_items[i] for i in expansion_indices]
    
    combined_items = paired_items + expanded_duplicates
    
    num_to_keep = len(combined_items)
    if 0.0 <= pruning_factor < 1.0:
         num_to_keep = max(0, int(len(combined_items) * (1.0 - pruning_factor)))

    final_items_selected = []
    if num_to_keep > 0 and combined_items:
        kept_indices = sorted(sample(range(len(combined_items)), num_to_keep))
        final_items_selected = [combined_items[i] for i in kept_indices]
    
    return tuple(zip(*final_items_selected)) if final_items_selected else ([], [])

# =============================================================================
# AUGMENTATION UTILITIES
# =============================================================================

def get_symbols(task: Dict) -> List[int]:
    """Extracts all unique symbols from task grids."""
    symbols = set()
    grids_to_check = []
    
    # Collect all input and output grids from train examples
    for ex in task.get('train', []):
        if isinstance(ex, dict):
            if 'input' in ex: grids_to_check.append(ex['input'])
            if 'output' in ex: grids_to_check.append(ex['output'])
    
    # Collect input grid from test example (if present)
    test_examples = task.get('test', [])
    if test_examples and isinstance(test_examples[0], dict) and 'input' in test_examples[0]:
        grids_to_check.append(test_examples[0]['input'])
    
    # Extract symbols from valid grids
    for grid in grids_to_check:
        if is_grid(grid):
            for row in grid:
                symbols.update(row)
    
    return sorted(list(symbols))

def get_colormaps(n_colors: int, n_maps: int) -> List[List[int]]:
    """Generates color mapping permutations."""
    base_colors = list(range(MAX_SYMBOLS))
    colormaps = []
    
    n_colors_to_permute = min(n_colors, MAX_SYMBOLS)
    
    if n_colors_to_permute <= 0:
        return [list(range(MAX_SYMBOLS))] * n_maps
    
    attempts = 0
    max_attempts = max(n_maps * 20, 2000)
    
    try:
        possible_partial_permutations = math.factorial(MAX_SYMBOLS) // math.factorial(MAX_SYMBOLS - n_colors_to_permute)
        use_set_for_dedup = 0 < possible_partial_permutations < 200000
    except (ValueError, OverflowError):
        use_set_for_dedup = False
    
    seen_partial_maps = set() if use_set_for_dedup else None
    
    while len(colormaps) < n_maps and attempts < max_attempts:
        attempts += 1
        
        permuted_part = sample(base_colors, n_colors_to_permute)
        
        is_map_unique = True
        if use_set_for_dedup:
            map_tuple = tuple(permuted_part)
            if map_tuple in seen_partial_maps:
                is_map_unique = False
            else:
                seen_partial_maps.add(map_tuple)
        else:
            if permuted_part in [cm[:n_colors_to_permute] for cm in colormaps]:
                is_map_unique = False
        
        if is_map_unique:
            full_map = list(permuted_part)
            remaining_symbols = [c for c in base_colors if c not in permuted_part]
            shuffle(remaining_symbols)
            full_map.extend(remaining_symbols)
            colormaps.append(full_map)
            
    while len(colormaps) < n_maps:
        if colormaps:
            colormaps.append(choice(colormaps))
        else:
            colormaps.append(list(range(MAX_SYMBOLS)))
            
    return colormaps

def get_n_augs(task: Dict, n: int) -> Tuple[List[Dict], List[Dict]]:
    """LEGACY FUNCTION - Redirects to new augmentation framework for backward compatibility."""
    try:
        from .augmentation_framework import get_n_augs_flexible
        debug_print(f"DEPRECATED: get_n_augs() redirecting to new flexible framework")
        tasks, decoders, stats = get_n_augs_flexible(task, n, 'inference')
        return tasks, decoders
    except ImportError:
        debug_print("Could not import new framework, using legacy implementation")
        # Fall back to legacy implementation if new framework unavailable
        return _get_n_augs_legacy(task, n)

def _get_n_augs_legacy(task: Dict, n: int) -> Tuple[List[Dict], List[Dict]]:
    """Legacy implementation - Generates n augmented versions of a task."""
    train_examples = task.get('train', [])
    if not isinstance(train_examples, list): 
        train_examples = []
    
    test_examples = task.get('test', [])
    has_valid_test_input = (
        isinstance(test_examples, list) and 
        len(test_examples) > 0 and 
        isinstance(test_examples[0], dict) and 
        'input' in test_examples[0] and 
        is_grid(test_examples[0]['input'])
    )
    
    if not has_valid_test_input:
        debug_print(f"get_n_augs: Invalid test input structure - test_examples: {len(test_examples) if isinstance(test_examples, list) else 'not_list'}")
        return [], []
    
    # Setup geometric transformations
    geom_transform_pairs = list(zip(
        [identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror],
        [identity, rot270, rot180, rot90, hmirror, vmirror, dmirror, cmirror]
    ))
    shuffle(geom_transform_pairs)
    
    # Setup permutations of training example order
    num_train_ex = len(train_examples)
    example_order_permutations = []
    if num_train_ex == 0:
        example_order_permutations = [[]]
    else:
        try:
            if num_train_ex <= 7 and math.factorial(num_train_ex) <= MAX_PERMUTATIONS_TO_SAMPLE:
                example_order_permutations = list(permutations(range(num_train_ex)))
            else:
                seen_perms = set()
                max_perm_attempts = MAX_PERMUTATIONS_TO_SAMPLE * 10
                current_attempts = 0
                while len(example_order_permutations) < MAX_PERMUTATIONS_TO_SAMPLE and current_attempts < max_perm_attempts:
                    current_attempts += 1
                    perm = list(range(num_train_ex))
                    shuffle(perm)
                    perm_tuple = tuple(perm)
                    if perm_tuple not in seen_perms:
                        example_order_permutations.append(list(perm))
                        seen_perms.add(perm_tuple)
        except Exception:
            example_order_permutations = [list(range(num_train_ex))]
    
    if not example_order_permutations:
        example_order_permutations = [list(range(num_train_ex))]
    shuffle(example_order_permutations)

    # Setup color mappings
    task_symbols = get_symbols(task)
    debug_print(f"get_n_augs: Task has {len(task_symbols)} unique symbols: {task_symbols}")
    color_map_list = get_colormaps(len(task_symbols), n) 
    debug_print(f"get_n_augs: Generated {len(color_map_list)} color mappings for {n} requested augmentations")
    shuffle(color_map_list)
    
    augmented_tasks = []
    decoder_descriptions = []
    
    num_geom = len(geom_transform_pairs)
    num_perms = len(example_order_permutations)
    num_colors = len(color_map_list)

    max_possible_unique_augs = num_geom * num_perms * num_colors
    num_augs_to_generate = min(n, max_possible_unique_augs)
    if num_augs_to_generate == 0 and n > 0:
        num_augs_to_generate = n

    generated_aug_signatures = set()

    for i in range(num_augs_to_generate):
        try:
            geom_encoder, geom_decoder = geom_transform_pairs[i % num_geom]
            example_indices_perm = example_order_permutations[i % num_perms]
            current_colormap = color_map_list[i % num_colors]

            current_aug_signature = (
                GEOM_FUNCTION_NAMES.get(geom_decoder, 'identity'), 
                tuple(example_indices_perm), 
                tuple(current_colormap)
            )

            if num_augs_to_generate < max_possible_unique_augs and current_aug_signature in generated_aug_signatures:
                if num_augs_to_generate == n:
                    pass
                else:
                    continue 
            generated_aug_signatures.add(current_aug_signature)
            
            color_map_forward = {original_color: current_colormap[original_color] for original_color in range(MAX_SYMBOLS)}
            color_map_inverse = {v: k for k, v in color_map_forward.items()}
            
            # Transform training examples
            transformed_train_exs = []
            for original_idx in example_indices_perm:
                if 0 <= original_idx < len(train_examples):
                    ex = train_examples[original_idx]
                    if not (isinstance(ex, dict) and 'input' in ex and 'output' in ex and \
                            is_grid(ex['input']) and is_grid(ex['output'])):
                        debug_print(f"get_n_augs: Skipping invalid training example at index {original_idx}")
                        continue
                    
                    try:
                        input_colored = [[color_map_forward.get(val, val) for val in r] for r in ex['input']]
                        output_colored = [[color_map_forward.get(val, val) for val in r] for r in ex['output']]
                        
                        input_transformed = geom_encoder(input_colored)
                        output_transformed = geom_encoder(output_colored)
                        
                        # Validate transformed grids
                        if is_grid(input_transformed) and is_grid(output_transformed):
                            transformed_train_exs.append({'input': input_transformed, 'output': output_transformed})
                        else:
                            debug_print(f"get_n_augs: Transformation produced invalid grid for training example {original_idx}")
                    except Exception as e:
                        debug_print(f"get_n_augs: Error transforming training example {original_idx}: {e}")
                        continue
            
            # Skip this augmentation if no valid training examples
            if not transformed_train_exs:
                debug_print(f"get_n_augs: Skipping augmentation {i} - no valid transformed training examples")
                continue
            
            # Transform test input
            try:
                original_test_input = task['test'][0]['input']
                test_input_colored = [[color_map_forward.get(val, val) for val in r] for r in original_test_input]
                test_input_transformed = geom_encoder(test_input_colored)
                
                # Validate transformed test input
                if not is_grid(test_input_transformed):
                    debug_print(f"get_n_augs: Skipping augmentation {i} - invalid transformed test input")
                    continue
                    
            except Exception as e:
                debug_print(f"get_n_augs: Error transforming test input for augmentation {i}: {e}")
                continue
            
            augmented_task_dict = {
                'train': transformed_train_exs,
                'test': [{'input': test_input_transformed}]
            }
            
            decoder_desc = {
                'geom_name': GEOM_FUNCTION_NAMES.get(geom_decoder, 'identity'),
                'colmap_inv': color_map_inverse
            }
            
            augmented_tasks.append(augmented_task_dict)
            decoder_descriptions.append(decoder_desc)
            
            if len(augmented_tasks) >= n:
                break

        except Exception as e:
            print(f"Error during augmentation generation (iteration {i}): {e}")
            continue
            
    current_generated_count = len(augmented_tasks)
    if current_generated_count < n and current_generated_count > 0:
        for _ in range(n - current_generated_count):
            idx_to_dup = choice(range(current_generated_count))
            augmented_tasks.append(augmented_tasks[idx_to_dup])
            decoder_descriptions.append(decoder_descriptions[idx_to_dup])

    return augmented_tasks, decoder_descriptions