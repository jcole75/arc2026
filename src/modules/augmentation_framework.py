
"""
Flexible augmentation framework for ARC Prize 2025 solution.

This module provides a modular augmentation system that allows:
1. Easy addition of new augmentation types
2. Separate configuration for TTT vs inference datasets
3. Support for reversible and non-reversible augmentations
4. Weighted sampling of augmentation types
"""

import math
from typing import Dict, List, Tuple, Any, Optional, Callable
from random import choice, randint, sample, shuffle, uniform
from abc import ABC, abstractmethod
from collections import Counter
import ast


try:
    from .grid_utils import is_grid
    from .config import AUGMENTATION_CONFIG, MAX_SYMBOLS, debug_print
    from .transformations import (
        identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror,
        GEOM_FUNCTIONS, GEOM_FUNCTION_NAMES, get_symbols, get_colormaps
    )
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from grid_utils import is_grid
    from config import AUGMENTATION_CONFIG, MAX_SYMBOLS, debug_print
    from transformations import (
        identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror,
        GEOM_FUNCTIONS, GEOM_FUNCTION_NAMES, get_symbols, get_colormaps
    )


class AugmentationBase(ABC):
    """Base class for all augmentation types."""
    
    def __init__(self, name: str, reversible: bool = True):
        self.name = name
        self.reversible = reversible
    
    @abstractmethod
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """
        Generate augmented versions of a task.
        
        Args:
            task: Original ARC task dictionary
            num_variants: Number of augmented variants to generate
        
        Returns:
            Tuple of (augmented_tasks, decoder_descriptions)
        """
        pass
    
    @abstractmethod
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """
        Apply decoder to reverse the augmentation.
        
        Args:
            grid: Grid to decode
            decoder_desc: Decoder description from augmentation
        
        Returns:
            Decoded grid
        """
        pass


class GeometricAugmentation(AugmentationBase):
    """Geometric transformations (rotation, mirroring)."""
    
    def __init__(self):
        super().__init__("geometric", reversible=True)
        self.transform_pairs = list(zip(
            [identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror],
            [identity, rot270, rot180, rot90, hmirror, vmirror, dmirror, cmirror]
        ))
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate geometric augmentations."""
        train_examples = task.get('train', [])
        test_examples = task.get('test', [])
        
        if not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        # Shuffle for variety
        transform_pairs = self.transform_pairs.copy()
        shuffle(transform_pairs)
        
        for i in range(num_variants):
            try:
                encoder, decoder = transform_pairs[i % len(transform_pairs)]
                
                # Transform training examples
                transformed_train = []
                for ex in train_examples:
                    if self._validate_example(ex):
                        transformed_train.append({
                            'input': encoder(ex['input']),
                            'output': encoder(ex['output'])
                        })
                
                # Transform test input
                test_input = task['test'][0]['input']
                transformed_test_input = encoder(test_input)
                
                if not transformed_train or not is_grid(transformed_test_input):
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(transformed_train)
                
                augmented_task = {
                    'train': transformed_train,
                    'test': [{'input': transformed_test_input}]
                }
                
                decoder_desc = {
                    'type': 'geometric',
                    'geom_name': GEOM_FUNCTION_NAMES.get(decoder, 'identity'),
                    'colmap_inv': {}  # Add empty color map for compatibility
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in geometric augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Apply geometric decoder."""
        try:
            geom_name = decoder_desc.get('geom_name', 'identity')
            geom_func = GEOM_FUNCTIONS.get(geom_name, identity)
            return geom_func(grid)
        except Exception as e:
            debug_print(f"Error applying geometric decoder: {e}")
            return [[0]]
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure for geometric augmentation."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class ColorAugmentation(AugmentationBase):
    """Color permutation augmentations."""
    
    def __init__(self):
        super().__init__("color", reversible=True)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate color augmentations."""
        if not self._validate_task(task):
            return [], []
        
        task_symbols = get_symbols(task)
        color_maps = get_colormaps(len(task_symbols), num_variants)
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i, color_map in enumerate(color_maps[:num_variants]):
            try:
                color_map_forward = {orig: color_map[orig] for orig in range(MAX_SYMBOLS)}
                color_map_inverse = {v: k for k, v in color_map_forward.items()}
                
                # Transform training examples
                transformed_train = []
                for ex in task.get('train', []):
                    if self._validate_example(ex):
                        input_colored = [[color_map_forward.get(val, val) for val in row] for row in ex['input']]
                        output_colored = [[color_map_forward.get(val, val) for val in row] for row in ex['output']]
                        transformed_train.append({'input': input_colored, 'output': output_colored})
                
                # Transform test input
                test_input = task['test'][0]['input']
                test_input_colored = [[color_map_forward.get(val, val) for val in row] for row in test_input]
                
                if not transformed_train:
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(transformed_train)
                
                augmented_task = {
                    'train': transformed_train,
                    'test': [{'input': test_input_colored}]
                }
                
                decoder_desc = {
                    'type': 'color',
                    'geom_name': 'identity',  # Add geometric identity for compatibility
                    'colmap_inv': color_map_inverse
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in color augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Apply color decoder."""
        try:
            colmap_inv = decoder_desc.get('colmap_inv', {})
            return [[colmap_inv.get(symbol, symbol) for symbol in row] for row in grid]
        except Exception as e:
            debug_print(f"Error applying color decoder: {e}")
            return [[0]]
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class OrderAugmentation(AugmentationBase):
    """Training example order permutation (non-reversible)."""
    
    def __init__(self):
        super().__init__("order", reversible=False)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate order augmentations."""
        train_examples = task.get('train', [])
        if not train_examples or not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        # Generate permutations
        num_train = len(train_examples)
        permutations = []
        for _ in range(num_variants * 2):  # Generate extra to ensure variety
            perm = list(range(num_train))
            shuffle(perm)
            if perm not in permutations:
                permutations.append(perm)
        
        for i, perm in enumerate(permutations[:num_variants]):
            try:
                # Reorder training examples
                reordered_train = [train_examples[idx] for idx in perm if idx < len(train_examples)]
                
                if not reordered_train:
                    continue
                
                augmented_task = {
                    'train': reordered_train,
                    'test': task['test'].copy()
                }
                
                decoder_desc = {
                    'type': 'order',
                    'permutation': perm
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in order augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Order augmentation is non-reversible, return as-is."""
        return grid
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        return (
            isinstance(task.get('train', []), list) and 
            len(task.get('train', [])) > 1 and
            isinstance(task.get('test', []), list) and 
            len(task.get('test', [])) > 0
        )


class NoiseAugmentation(AugmentationBase):
    """Add random noise to grids (non-reversible)."""
    
    def __init__(self):
        super().__init__("noise", reversible=False)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate noise augmentations."""
        if not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i in range(num_variants):
            try:
                noise_prob = uniform(0.01, 0.05)  # Low noise probability
                
                # Add noise to training examples
                noisy_train = []
                for ex in task.get('train', []):
                    if self._validate_example(ex):
                        noisy_input = self._add_noise(ex['input'], noise_prob)
                        noisy_train.append({'input': noisy_input, 'output': ex['output']})
                
                # Add noise to test input
                test_input = task['test'][0]['input']
                noisy_test_input = self._add_noise(test_input, noise_prob)
                
                if not noisy_train:
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(noisy_train)
                
                augmented_task = {
                    'train': noisy_train,
                    'test': [{'input': noisy_test_input}]
                }
                
                decoder_desc = {
                    'type': 'noise',
                    'noise_prob': noise_prob
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in noise augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Noise augmentation is non-reversible, return as-is."""
        return grid
    
    def _add_noise(self, grid: List[List[int]], noise_prob: float) -> List[List[int]]:
        """Add random noise to a grid."""
        noisy_grid = []
        for row in grid:
            noisy_row = []
            for cell in row:
                if uniform(0, 1) < noise_prob:
                    noisy_row.append(randint(0, 9))  # Random color
                else:
                    noisy_row.append(cell)
            noisy_grid.append(noisy_row)
        return noisy_grid
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class CropAugmentation(AugmentationBase):
    """Random cropping augmentation (non-reversible)."""
    
    def __init__(self):
        super().__init__("crop", reversible=False)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate crop augmentations."""
        if not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i in range(num_variants):
            try:
                # Determine crop parameters based on grid sizes
                min_height, min_width = self._get_min_dimensions(task)
                if min_height < 3 or min_width < 3:
                    continue  # Skip if grids too small
                
                crop_height = randint(max(2, min_height - 2), min_height)
                crop_width = randint(max(2, min_width - 2), min_width)
                
                # Crop training examples
                cropped_train = []
                for ex in task.get('train', []):
                    if self._validate_example(ex):
                        cropped_input = self._crop_grid(ex['input'], crop_height, crop_width)
                        cropped_output = self._crop_grid(ex['output'], crop_height, crop_width)
                        if cropped_input and cropped_output:
                            cropped_train.append({'input': cropped_input, 'output': cropped_output})
                
                # Crop test input
                test_input = task['test'][0]['input']
                cropped_test_input = self._crop_grid(test_input, crop_height, crop_width)
                
                if not cropped_train or not cropped_test_input:
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(cropped_train)
                
                augmented_task = {
                    'train': cropped_train,
                    'test': [{'input': cropped_test_input}]
                }
                
                decoder_desc = {
                    'type': 'crop',
                    'crop_height': crop_height,
                    'crop_width': crop_width
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in crop augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Crop augmentation is non-reversible, return as-is."""
        return grid
    
    def _get_min_dimensions(self, task: Dict) -> Tuple[int, int]:
        """Get minimum grid dimensions in the task."""
        min_height, min_width = float('inf'), float('inf')
        
        for ex in task.get('train', []):
            if self._validate_example(ex):
                min_height = min(min_height, len(ex['input']), len(ex['output']))
                min_width = min(min_width, len(ex['input'][0]), len(ex['output'][0]))
        
        test_input = task['test'][0]['input']
        min_height = min(min_height, len(test_input))
        min_width = min(min_width, len(test_input[0]))
        
        return int(min_height), int(min_width)
    
    def _crop_grid(self, grid: List[List[int]], target_height: int, target_width: int) -> Optional[List[List[int]]]:
        """Crop grid to target dimensions."""
        if len(grid) < target_height or len(grid[0]) < target_width:
            return None
        
        start_row = randint(0, len(grid) - target_height)
        start_col = randint(0, len(grid[0]) - target_width)
        
        return [
            row[start_col:start_col + target_width] 
            for row in grid[start_row:start_row + target_height]
        ]
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class DuplicateAugmentation(AugmentationBase):
    """Duplicate augmentation that creates extra copies of the same riddle (non-reversible)."""
    
    def __init__(self):
        super().__init__("duplicate", reversible=False)
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate duplicate augmentations - just copies of the original task."""
        if not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i in range(num_variants):
            try:
                # Create copy of the task with shuffled training examples
                train_copy = [ex.copy() for ex in task.get('train', [])]
                shuffle(train_copy)  # Shuffle training examples for better diversity
                
                augmented_task = {
                    'train': train_copy,
                    'test': [ex.copy() for ex in task.get('test', [])]
                }
                
                decoder_desc = {
                    'type': 'duplicate',
                    'copy_number': i + 1
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in duplicate augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Duplicate augmentation is non-reversible, return as-is."""
        return grid
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        return (
            isinstance(task.get('train', []), list) and 
            isinstance(task.get('test', []), list) and 
            len(task.get('test', [])) > 0
        )


class MixupAugmentation(AugmentationBase):
    """Mixup augmentation that combines tasks by adding numbers mod 10 (non-reversible)."""
    
    def __init__(self):
        super().__init__("mixup", reversible=False)
        self.other_tasks = []  # Will be set externally
    
    def set_task_pool(self, tasks: List[Dict]):
        """Set the pool of tasks to mix with."""
        self.other_tasks = tasks
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate mixup augmentations by combining with other tasks."""
        if not self._validate_task(task) or not self.other_tasks:
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i in range(num_variants):
            try:
                # Select a random task to mix with
                other_task = choice(self.other_tasks)
                if not self._validate_task(other_task):
                    continue
                
                # Mix training examples
                mixed_train = []
                for j, ex in enumerate(task.get('train', [])):
                    if self._validate_example(ex) and j < len(other_task.get('train', [])):
                        other_ex = other_task['train'][j]
                        if self._validate_example(other_ex):
                            mixed_input = self._mix_grids(ex['input'], other_ex['input'])
                            mixed_output = self._mix_grids(ex['output'], other_ex['output'])
                            if mixed_input and mixed_output:
                                mixed_train.append({'input': mixed_input, 'output': mixed_output})
                
                # Mix test input
                test_input = task['test'][0]['input']
                other_test_input = other_task['test'][0]['input'] if other_task.get('test') else test_input
                mixed_test_input = self._mix_grids(test_input, other_test_input)
                
                if not mixed_train or not mixed_test_input:
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(mixed_train)
                
                augmented_task = {
                    'train': mixed_train,
                    'test': [{'input': mixed_test_input}]
                }
                
                decoder_desc = {
                    'type': 'mixup',
                    'mix_ratio': 0.5  # Equal mixing
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in mixup augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Mixup augmentation is non-reversible, return as-is."""
        return grid
    
    def _mix_grids(self, grid1: List[List[int]], grid2: List[List[int]]) -> Optional[List[List[int]]]:
        """Mix two grids by adding values mod 10."""
        try:
            # Pad grids to match the largest dimensions
            max_height = max(len(grid1), len(grid2))
            max_width = max(len(grid1[0]) if grid1 else 0, len(grid2[0]) if grid2 else 0)
            
            # Get dominant colors for padding
            dominant_color1 = self._get_dominant_color(grid1)
            dominant_color2 = self._get_dominant_color(grid2)
            
            # Pad grid1 to max dimensions
            padded_grid1 = []
            for i in range(max_height):
                if i < len(grid1):
                    row = grid1[i][:]  # Copy existing row
                    # Pad row to max width if needed
                    while len(row) < max_width:
                        row.append(dominant_color1)
                    padded_grid1.append(row)
                else:
                    # Add entirely new row with dominant color
                    padded_grid1.append([dominant_color1] * max_width)
            
            # Pad grid2 to max dimensions
            padded_grid2 = []
            for i in range(max_height):
                if i < len(grid2):
                    row = grid2[i][:]  # Copy existing row
                    # Pad row to max width if needed
                    while len(row) < max_width:
                        row.append(dominant_color2)
                    padded_grid2.append(row)
                else:
                    # Add entirely new row with dominant color
                    padded_grid2.append([dominant_color2] * max_width)
            
            # Mix the padded grids
            mixed_grid = []
            for row1, row2 in zip(padded_grid1, padded_grid2):
                mixed_row = [(val1 + val2) % 10 for val1, val2 in zip(row1, row2)]
                mixed_grid.append(mixed_row)
            
            return mixed_grid
        except Exception as e:
            debug_print(f"Error mixing grids: {e}")
            return None
    
    def _get_dominant_color(self, grid: List[List[int]]) -> int:
        """Get the most frequent (dominant) color in a grid."""
        if not grid:
            return 0
        
        # Count color frequencies
        color_counts = {}
        for row in grid:
            for cell in row:
                color_counts[cell] = color_counts.get(cell, 0) + 1
        
        # Return the most frequent color, defaulting to 0 if empty
        if not color_counts:
            return 0
        
        return max(color_counts.keys(), key=lambda k: color_counts[k])
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class InputOutputSwapAugmentation(AugmentationBase):
    """Input-output swap augmentation with configurable probability (non-reversible)."""
    
    def __init__(self, swap_probability: float = 0.5):
        super().__init__("input_output_swap", reversible=False)
        self.swap_probability = swap_probability
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate input-output swap augmentations."""
        if not self._validate_task(task):
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        for i in range(num_variants):
            try:
                # Process training examples with probability-based swapping
                swapped_train = []
                swap_decisions = []
                
                for ex in task.get('train', []):
                    if self._validate_example(ex):
                        should_swap = uniform(0, 1) < self.swap_probability
                        swap_decisions.append(should_swap)
                        
                        if should_swap:
                            swapped_train.append({
                                'input': [row[:] for row in ex['output']],  # Deep copy
                                'output': [row[:] for row in ex['input']]   # Deep copy
                            })
                        else:
                            swapped_train.append({
                                'input': [row[:] for row in ex['input']],   # Deep copy
                                'output': [row[:] for row in ex['output']]  # Deep copy
                            })
                
                # Test input remains the same (we don't know the test output)
                test_input = task['test'][0]['input']
                swapped_test_input = [row[:] for row in test_input]  # Deep copy
                
                if not swapped_train:
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(swapped_train)
                
                augmented_task = {
                    'train': swapped_train,
                    'test': [{'input': swapped_test_input}]
                }
                
                decoder_desc = {
                    'type': 'input_output_swap',
                    'swap_probability': self.swap_probability,
                    'swap_decisions': swap_decisions
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in input-output swap augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Input-output swap augmentation is non-reversible, return as-is."""
        return grid
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class CombinedAugmentation(AugmentationBase):
    """Combined geometric + color augmentation (like original system)."""
    
    def __init__(self):
        super().__init__("geometric_color", reversible=True)
        self.geometric = GeometricAugmentation()
        self.color = ColorAugmentation()
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate combined geometric + color augmentations."""
        train_examples = task.get('train', [])
        test_examples = task.get('test', [])
        
        
        if not self._validate_task(task):
            debug_print(f"  Task validation failed for combined augmentation")
            return [], []
        
        augmented_tasks = []
        decoder_descriptions = []
        
        # Setup geometric transformations
        transform_pairs = list(zip(
            [identity, rot90, rot180, rot270, hmirror, vmirror, dmirror, cmirror],
            [identity, rot270, rot180, rot90, hmirror, vmirror, dmirror, cmirror]
        ))
        shuffle(transform_pairs)
        
        # Setup color mappings
        task_symbols = get_symbols(task)
        color_maps = get_colormaps(len(task_symbols), num_variants)
        shuffle(color_maps)
        
        
        for i in range(num_variants):
            try:
                encoder, decoder = transform_pairs[i % len(transform_pairs)]
                color_map = color_maps[i % len(color_maps)]
                
                color_map_forward = {orig: color_map[orig] for orig in range(MAX_SYMBOLS)}
                color_map_inverse = {v: k for k, v in color_map_forward.items()}
                
                # Transform training examples
                transformed_train = []
                for ex in train_examples:
                    if self._validate_example(ex):
                        # Apply color mapping first
                        input_colored = [[color_map_forward.get(val, val) for val in row] for row in ex['input']]
                        output_colored = [[color_map_forward.get(val, val) for val in row] for row in ex['output']]
                        
                        # Then apply geometric transformation
                        input_transformed = encoder(input_colored)
                        output_transformed = encoder(output_colored)
                        
                        if is_grid(input_transformed) and is_grid(output_transformed):
                            transformed_train.append({'input': input_transformed, 'output': output_transformed})
                
                # Transform test input
                test_input = task['test'][0]['input']
                test_input_colored = [[color_map_forward.get(val, val) for val in row] for row in test_input]
                test_input_transformed = encoder(test_input_colored)
                
                if not transformed_train or not is_grid(test_input_transformed):
                    continue
                
                # Shuffle training examples for better diversity
                shuffle(transformed_train)
                
                augmented_task = {
                    'train': transformed_train,
                    'test': [{'input': test_input_transformed}]
                }
                
                decoder_desc = {
                    'type': 'geometric_color',
                    'geom_name': GEOM_FUNCTION_NAMES.get(decoder, 'identity'),
                    'colmap_inv': color_map_inverse
                }
                
                augmented_tasks.append(augmented_task)
                decoder_descriptions.append(decoder_desc)
                
            except Exception as e:
                debug_print(f"Error in combined augmentation {i}: {e}")
                continue
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Apply combined decoder (color then geometric)."""
        try:
            # Apply color mapping first
            colmap_inv = decoder_desc.get('colmap_inv', {})
            grid_color_mapped = [[colmap_inv.get(symbol, symbol) for symbol in row] for row in grid]
            
            # Then apply geometric transformation
            geom_name = decoder_desc.get('geom_name', 'identity')
            geom_func = GEOM_FUNCTIONS.get(geom_name, identity)
            return geom_func(grid_color_mapped)
        except Exception as e:
            debug_print(f"Error applying combined decoder: {e}")
            return [[0]]
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure."""
        test_examples = task.get('test', [])
        return (
            isinstance(test_examples, list) and 
            len(test_examples) > 0 and 
            isinstance(test_examples[0], dict) and 
            'input' in test_examples[0] and 
            is_grid(test_examples[0]['input'])
        )
    
    def _validate_example(self, ex: Dict) -> bool:
        """Validate training example."""
        return (
            isinstance(ex, dict) and 
            'input' in ex and 'output' in ex and 
            is_grid(ex['input']) and is_grid(ex['output'])
        )


class CombineAugmentation(AugmentationBase):
    """Combine multiple tasks into one mega-task (experimental)."""
    
    def __init__(self):
        super().__init__("combine", reversible=True)
    
    def augment(self, task: Dict, num_variants: int, method: str = None, num_to_combine: int = None) -> Tuple[List[Dict], List[Dict]]:
        """Generate combine augmentations by merging multiple tasks.
        
        Args:
            task: The original task to augment
            num_variants: Number of variants to generate
            method: Optional specific method to use ('horizontal', 'vertical', etc.)
            num_to_combine: Optional specific number of tasks to combine
        """
        if not self._validate_task(task):
            debug_print(f"  Task validation failed for combine augmentation")
            return [], []
        
        # For now, create synthetic combined tasks by duplicating and transforming the current task
        # In a full implementation, this would access a task pool to actually combine different tasks
        augmented_tasks = []
        decoder_descriptions = []
        
        config = AUGMENTATION_CONFIG.get('combine', {})
        max_combine = config.get('max_tasks_to_combine', 3)
        methods = config.get('test_board_combination_methods', ['horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical'])
        augment_train_pairs = config.get('augment_train_pairs', True)
        
        generated_count = 0
        max_attempts_per_variant = 5  # Maximum retry attempts for each variant
        
        for i in range(num_variants):
            variant_generated = False
            
            for attempt in range(max_attempts_per_variant):
                try:
                    # Use provided method or randomly select one
                    variant_method = method if method else choice(methods)
                    variant_num_combine = num_to_combine if num_to_combine else randint(2, min(max_combine, 3))
                    
                    result = self._create_combined_task(task, variant_num_combine, variant_method, augment_train_pairs)
                    
                    # Check if combination failed
                    if result is None or result[0] is None:
                        debug_print(f"  Combine variant {i+1}, attempt {attempt+1} failed - combination returned None")
                        continue  # Try again with different parameters
                        
                    combined_task, original_sizes, variant_transformations = result
                    
                    # Validate that we have a proper combined task
                    if not combined_task or not combined_task.get('test') or not original_sizes:
                        debug_print(f"  Combine variant {i+1}, attempt {attempt+1} produced invalid result")
                        continue  # Try again with different parameters
                    
                    decoder_desc = {
                        'type': 'combine',
                        'method': variant_method,
                        'num_combined': variant_num_combine,
                        'original_sizes': original_sizes,
                        'separator_color': 9 if variant_method.startswith('color_separator') else None,
                        'variant_transformations': variant_transformations
                    }
                    
                    augmented_tasks.append(combined_task)
                    decoder_descriptions.append(decoder_desc)
                    generated_count += 1
                    variant_generated = True
                    
                    break  # Success, move to next variant
                    
                except Exception as e:
                    debug_print(f"Error in combine augmentation variant {i+1}, attempt {attempt+1}: {e}")
                    continue  # Try again with different parameters
            
            if not variant_generated:
                debug_print(f"  Failed to generate combine variant {i+1} after {max_attempts_per_variant} attempts - excluding this item")
        
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """
        Split the combined output, reverse all transformations, vote on the results,
        and return the single prediction with the highest vote.
        """
        try:
            # Use the multi-task decoder to get all fully decoded candidate grids
            candidate_grids, _ = self.apply_decoder_multi_task(grid, decoder_desc)
            
            if not candidate_grids:
                debug_print(f"Combine decoder: No candidate grids from multi-task decoder. Returning original.")
                return grid

            # Filter for valid grids before voting
            valid_candidates = [g for g in candidate_grids if is_grid(g)]
            
            if not valid_candidates:
                debug_print(f"Combine decoder: No valid candidates after decoding. Returning original.")
                return grid
                
            # Vote for the best candidate by converting grids to a hashable string
            grid_counts = Counter(str(g) for g in valid_candidates)
            
            if not grid_counts:
                return grid # Should not be reached if valid_candidates is not empty
            
            # Find the grid string with the most votes
            most_common_grid_str, vote_count = grid_counts.most_common(1)[0]
            
            debug_print(f"Combine decoder: Voted from {len(valid_candidates)} candidates. Winner has {vote_count} votes.")
            
            # Convert the winning string representation back to a grid
            try:
                best_grid = ast.literal_eval(most_common_grid_str)
                return best_grid if is_grid(best_grid) else valid_candidates[0]
            except (ValueError, SyntaxError):
                debug_print("Combine decoder: Error converting winning grid string back to list.")
                return valid_candidates[0] # Fallback to first valid candidate

        except Exception as e:
            debug_print(f"Error applying combine decoder with voting: {e}")
            return grid
    
    def apply_decoder_multi_task(self, model_output: Any, decoder_desc: Dict) -> Tuple[List[List[List[int]]], Optional[List[List[int]]]]:
        """
        Parse and split a combined output back into ALL constituent parts for multi-task voting.
        This method can handle either a pre-parsed grid or the raw text output from the model.
        It now also reverses the individual transformations applied to each sub-task.
        
        Args:
            model_output: The combined output to decode (can be a grid or raw text string).
            decoder_desc: The decoder description with metadata.

        Returns:
            Tuple of (list_of_split_and_reversed_grids, combined_grid).
            `combined_grid` is the large grid before splitting, for visualization.
        """
        try:
            combined_grid = None
            if isinstance(model_output, str):
                combined_grid = self._parse_combined_grid_from_text(model_output, decoder_desc)
            elif isinstance(model_output, list):
                combined_grid = model_output
            
            if not combined_grid:
                debug_print(f"Could not parse or obtain a valid combined grid from model output.")
                return [], None

            method = decoder_desc.get('method', 'horizontal')
            original_sizes = decoder_desc.get('original_sizes', [])
            separator_color = decoder_desc.get('separator_color', 9)
            variant_transformations = decoder_desc.get('variant_transformations', [])
            
            debug_print(f"Applying multi-task combine decoder: method={method}, sizes={len(original_sizes)}, transforms={len(variant_transformations)}")
            
            # Step 1: Use the safe split function to separate spatially
            split_grids, success = self._split_combined_grid(combined_grid, method, original_sizes, separator_color)
            
            if success and split_grids:
                debug_print(f"Successfully split into {len(split_grids)} grids")
                
                # Step 2: Reverse individual transformations for each split grid
                fully_decoded_grids = []
                if len(split_grids) != len(variant_transformations):
                    debug_print(f"Warning: Mismatch between split grids ({len(split_grids)}) and transform info ({len(variant_transformations)}). Reversing without transform info.")
                    return split_grids, combined_grid

                for i, (split_grid, transform_info) in enumerate(zip(split_grids, variant_transformations)):
                    if is_grid(split_grid):
                        reversed_grid = self._reverse_transformation(split_grid, transform_info)
                        fully_decoded_grids.append(reversed_grid)
                    else:
                        debug_print(f"Warning: Split grid #{i} is invalid, skipping transform reversal.")
                        fully_decoded_grids.append(split_grid)
                
                debug_print(f"Successfully reversed transforms for {len(fully_decoded_grids)} grids")
                return fully_decoded_grids, combined_grid
            else:
                debug_print(f"Multi-task split failed, returning original as single task")
                return [combined_grid], combined_grid
            
        except Exception as e:
            debug_print(f"Error applying multi-task combine decoder: {e}")
            return [model_output] if isinstance(model_output, list) else [], None


    def _parse_combined_grid_from_text(self, text: str, decoder_desc: Dict) -> Optional[List[List[int]]]:
        """
        Strictly parse the model's text output into a combined grid using decoder metadata.
        This prevents issues with ragged or incorrectly sized model outputs.
        """
        import re
        try:
            # 1. Clean and split the text, same logic as output_to_string
            cleaned_output = re.sub(r'[^0-9 .]', '', text)
            parts = cleaned_output.split('.')[0].strip().split(' ')
            valid_parts = [part for part in parts if part]

            # 2. CRITICAL FIX: Skip the first 4 metadata parts (totsiz, h, w, symbols)
            if len(valid_parts) <= 4:
                debug_print(f"Strict parse failed: Not enough parts in output. Got {len(valid_parts)}, expected > 4.")
                return None
            
            grid_row_strings = valid_parts[4:]
            
            # 3. Convert the remaining parts (row strings) into a grid
            grid = []
            for row_str in grid_row_strings:
                if row_str.isdigit():
                    grid.append([int(d) for d in row_str])
            
            if not is_grid(grid):
                debug_print(f"Strict parse failed: Reconstructed grid is invalid. Parsed {len(grid)} rows.")
                return None

            # 4. Validate the parsed grid against the expected dimensions from the decoder
            method = decoder_desc.get('method', 'horizontal')
            original_sizes = decoder_desc.get('original_sizes', [])
            num_combined = len(original_sizes)
            
            if num_combined == 0:
                 debug_print(f"Strict parse failed: Decoder has no original_sizes.")
                 return None

            expected_h, expected_w = 0, 0
            if 'horizontal' in method:
                expected_h = max(s.get('height', 0) for s in original_sizes)
                expected_w = sum(s.get('width', 0) for s in original_sizes)
                if 'separator' in method: 
                    expected_h += (num_combined - 1)
            elif 'vertical' in method:
                expected_h = sum(s.get('height', 0) for s in original_sizes)
                expected_w = max(s.get('width', 0) for s in original_sizes)
                if 'separator' in method: 
                    expected_w += (num_combined - 1)

            actual_h, actual_w = (len(grid), len(grid[0])) if grid and grid[0] else (0, 0)

            if actual_h != expected_h or actual_w != expected_w:
                debug_print(f"Strict parse failed: Dimension mismatch. Expected {expected_w}x{expected_h}, got {actual_w}x{actual_h}.")
                return None

            debug_print(f"Strict parse successful: Created {actual_w}x{actual_h} grid.")
            return grid
        
        except Exception as e:
            debug_print(f"Exception in _parse_combined_grid_from_text: {e}")
            return None

    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure for combine augmentation."""
        train_examples = task.get('train', [])
        test_examples = task.get('test', [])
        return (
            isinstance(train_examples, list) and len(train_examples) > 0 and
            isinstance(test_examples, list) and len(test_examples) > 0 and
            'input' in test_examples[0] and is_grid(test_examples[0]['input'])
        )
    
    def _create_combined_task(self, task: Dict, num_to_combine: int, method: str, augment_train_pairs: bool = True) -> Tuple[Dict, List[Dict], List[Dict]]:
        """Create a synthetic combined task by replicating the current task."""
        # For simplicity, we'll create variations of the same task and combine them
        # In a real implementation, this would combine different tasks from a task pool
        
        original_train = task.get('train', [])
        original_test = task.get('test', [{}])[0].get('input', [])
        
        # Implement user suggestion: vary combinations between training and test
        # Training examples might use fewer combinations than test, or vice versa
        # This makes the test item surprising but understandable
        
        variation_strategy = choice(['train_more', 'test_more', 'same'])
        
        if variation_strategy == 'train_more':
            # Training has more combinations, test has fewer
            train_num_combine = num_to_combine
            test_num_combine = max(2, num_to_combine - 1)
        elif variation_strategy == 'test_more':
            # Test has more combinations, training has fewer  
            train_num_combine = max(2, num_to_combine - 1)
            test_num_combine = num_to_combine
        else:
            # Same number for both (original behavior)
            train_num_combine = num_to_combine
            test_num_combine = num_to_combine
        
        
        # Create multiple variations by applying different transformations
        train_tasks_to_combine = []
        test_tasks_to_combine = []
        original_sizes = []
        
        # Create training task variants
        for i in range(train_num_combine):
            if i == 0:
                variant_task = task.copy()
            else:
                variant_task = self._create_task_variant(task, i, 'enhanced')
            train_tasks_to_combine.append(variant_task)
        
        # Create test task variants (potentially different number)
        # Track transformation information for proper decoding
        variant_transformations = []
        for i in range(test_num_combine):
            if i == 0:
                variant_task = task.copy()
                transform_info = {'type': 'original', 'params': None, 'variant_index': 0}
            else:
                variant_task, transform_info = self._create_task_variant_with_transform_info(task, i, 'enhanced')
            test_tasks_to_combine.append(variant_task)
            variant_transformations.append(transform_info)
            
            # Store original test input size for decoder
            test_input = variant_task.get('test', [{}])[0].get('input', [])
            if test_input:
                original_sizes.append({
                    'width': len(test_input[0]) if test_input else 1,
                    'height': len(test_input)
                })
        
        # Handle training examples based on augment_train_pairs setting
        combined_train = []
        
        if augment_train_pairs:
            # Original behavior: combine training examples using the same method as test data
            
            # First, collect all training examples from different training task variants
            train_collections = []
            for variant_task in train_tasks_to_combine:
                train_examples = variant_task.get('train', [])
                train_collections.append(train_examples)
            
            # Determine how many training examples to create
            max_train_examples = max(len(collection) for collection in train_collections) if train_collections else 0
            
            # Create combined training examples by spatially combining inputs and outputs
            for train_idx in range(max_train_examples):
                train_input_boards = []
                train_output_boards = []
                
                # Collect inputs and outputs from each task variant for this training example index
                for collection in train_collections:
                    if train_idx < len(collection):
                        train_input_boards.append(collection[train_idx].get('input', []))
                        train_output_boards.append(collection[train_idx].get('output', []))
                    else:
                        # If this task has fewer training examples, use the last one
                        if collection:
                            train_input_boards.append(collection[-1].get('input', []))
                            train_output_boards.append(collection[-1].get('output', []))
                
                # Combine the inputs and outputs using the same method as test data
                if train_input_boards:
                    combined_train_input, _, train_input_success = self._validate_and_combine_grids(
                        train_input_boards, method, 9
                    )
                    combined_train_output, _, train_output_success = self._validate_and_combine_grids(
                        train_output_boards, method, 9
                    )
                    
                    if train_input_success and train_output_success:
                        combined_train.append({
                            'input': combined_train_input,
                            'output': combined_train_output
                        })
            
            # If no combined training examples were created, fall back to merging individual examples
            if not combined_train:
                for variant_task in train_tasks_to_combine:
                    combined_train.extend(variant_task.get('train', []))
        else:
            # New behavior: don't augment training pairs, just use original training examples
            combined_train = original_train.copy() if original_train else []
        
        # Combine test boards based on method with validation (using test task variants)
        test_input_boards = [variant.get('test', [{}])[0].get('input', []) for variant in test_tasks_to_combine]
        test_output_boards = [variant.get('test', [{}])[0].get('output', []) for variant in test_tasks_to_combine if 'output' in variant.get('test', [{}])[0]]
        
        # Use the new validated combination function for test inputs
        combined_test_input, test_original_sizes, test_input_success = self._validate_and_combine_grids(
            test_input_boards, method, 9  # separator_color
        )
        
        if not test_input_success:
            debug_print(f"Failed to combine test input boards for method {method}")
            return None, []  # Signal failure
        
        # Try to combine test outputs if they exist (for TTT training)
        combined_test_output = None
        if test_output_boards and len(test_output_boards) == len(test_input_boards):
            combined_test_output, _, test_output_success = self._validate_and_combine_grids(
                test_output_boards, method, 9  # separator_color
            )
            if not test_output_success:
                debug_print(f"Failed to combine test output boards for method {method}, proceeding without combined test output")
                combined_test_output = None
        
        # Store the original sizes for decoding
        original_sizes = test_original_sizes
        
        # Training examples have been combined above using the same method as test data
        
        # Shuffle the training pairs after combining as requested
        shuffle(combined_train)
        
        # Create the test case with combined input and output (if available)
        test_case = {'input': combined_test_input}
        if combined_test_output is not None:
            test_case['output'] = combined_test_output
        
        combined_task = {
            'train': combined_train,
            'test': [test_case]
        }
        
        return combined_task, original_sizes, variant_transformations
    
    def _create_task_variant(self, task: Dict, variant_index: int, mode: str = 'simple') -> Dict:
        """Create a variant of the task with different transformation strategies."""
        # For simplicity, just apply transformations to the original task
        # In a real implementation, this would be a different task entirely
        import copy
        variant = copy.deepcopy(task)
        
        if mode == 'enhanced':
            # Enhanced mode: Apply more varied transformations
            transformations = [
                ('color_shift', 1),
                ('color_shift', 2),
                ('color_shift', 3),
                ('mirror_horizontal', None),
                ('mirror_vertical', None),
                ('rotate_90', None),
                ('color_invert', None),
                ('color_swap', (1, 2)),  # Swap colors 1 and 2
                ('color_swap', (0, 3)),  # Swap colors 0 and 3
            ]
            
            # Select transformation based on variant index
            if variant_index > 0 and variant_index <= len(transformations):
                transform_type, param = transformations[variant_index - 1]
                variant = self._apply_transformation(variant, transform_type, param)
        else:
            # Simple mode: Just color shifts
            if variant_index == 1:
                variant = self._apply_color_shift(variant, 1)
            elif variant_index == 2:
                variant = self._apply_color_shift(variant, 2)
        
        return variant
    
    def _create_task_variant_with_transform_info(self, task: Dict, variant_index: int, mode: str = 'simple') -> Tuple[Dict, Dict]:
        """Create a variant of the task and return transformation info for decoding."""
        import copy
        variant = copy.deepcopy(task)
        
        if mode == 'enhanced':
            # Enhanced mode: Apply more varied transformations
            transformations = [
                ('color_shift', 1),
                ('color_shift', 2),
                ('color_shift', 3),
                ('mirror_horizontal', None),
                ('mirror_vertical', None),
                ('rotate_90', None),
                ('color_invert', None),
                ('color_swap', (1, 2)),  # Swap colors 1 and 2
                ('color_swap', (0, 3)),  # Swap colors 0 and 3
            ]
            
            # Select transformation based on variant index
            if variant_index > 0 and variant_index <= len(transformations):
                transform_type, param = transformations[variant_index - 1]
                variant = self._apply_transformation(variant, transform_type, param)
                
                # Return transformation info for decoding
                return variant, {
                    'type': transform_type,
                    'params': param,
                    'variant_index': variant_index
                }
        else:
            # Simple mode: Just color shifts
            if variant_index == 1:
                variant = self._apply_color_shift(variant, 1)
                return variant, {'type': 'color_shift', 'params': 1, 'variant_index': variant_index}
            elif variant_index == 2:
                variant = self._apply_color_shift(variant, 2)
                return variant, {'type': 'color_shift', 'params': 2, 'variant_index': variant_index}
        
        # No transformation applied
        return variant, {'type': 'original', 'params': None, 'variant_index': variant_index}
    
    def _apply_transformation(self, task: Dict, transform_type: str, param) -> Dict:
        """Apply various transformations to create meaningful task variants."""
        if transform_type == 'color_shift':
            return self._apply_color_shift(task, param)
        elif transform_type == 'mirror_horizontal':
            return self._apply_mirror(task, 'horizontal')
        elif transform_type == 'mirror_vertical':
            return self._apply_mirror(task, 'vertical')
        elif transform_type == 'rotate_90':
            return self._apply_rotation(task, 90)
        elif transform_type == 'color_invert':
            return self._apply_color_invert(task)
        elif transform_type == 'color_swap':
            color1, color2 = param
            return self._apply_color_swap(task, color1, color2)
        else:
            return task  # Unknown transformation, return original
    
    def _apply_color_shift(self, task: Dict, shift: int) -> Dict:
        """Apply a simple color shift to create variety."""
        def shift_color(color):
            return (color + shift) % 10
        
        def shift_grid(grid):
            return [[shift_color(cell) for cell in row] for row in grid]
        
        shifted_task = {}
        if 'train' in task:
            shifted_task['train'] = []
            for example in task['train']:
                shifted_example = {}
                if 'input' in example:
                    shifted_example['input'] = shift_grid(example['input'])
                if 'output' in example:
                    shifted_example['output'] = shift_grid(example['output'])
                shifted_task['train'].append(shifted_example)
        
        if 'test' in task:
            shifted_task['test'] = []
            for example in task['test']:
                shifted_example = {}
                if 'input' in example:
                    shifted_example['input'] = shift_grid(example['input'])
                if 'output' in example:
                    shifted_example['output'] = shift_grid(example['output'])
                shifted_task['test'].append(shifted_example)
        
        return shifted_task
    
    def _apply_mirror(self, task: Dict, direction: str) -> Dict:
        """Apply mirroring transformation."""
        def mirror_grid(grid):
            if direction == 'horizontal':
                return [row[::-1] for row in grid]  # Reverse each row
            elif direction == 'vertical':
                return grid[::-1]  # Reverse row order
            return grid
        
        return self._apply_grid_transformation(task, mirror_grid)
    
    def _apply_rotation(self, task: Dict, degrees: int) -> Dict:
        """Apply rotation transformation."""
        def rotate_grid_90(grid):
            if not grid:
                return grid
            # Rotate 90 degrees clockwise: transpose then reverse each row
            rows, cols = len(grid), len(grid[0]) if grid else 0
            rotated = [[0] * rows for _ in range(cols)]
            for r in range(rows):
                for c in range(cols):
                    rotated[c][rows - 1 - r] = grid[r][c]
            return rotated
        
        def rotate_grid(grid):
            if degrees == 90:
                return rotate_grid_90(grid)
            elif degrees == 180:
                return rotate_grid_90(rotate_grid_90(grid))
            elif degrees == 270:
                return rotate_grid_90(rotate_grid_90(rotate_grid_90(grid)))
            return grid
        
        return self._apply_grid_transformation(task, rotate_grid)
    
    def _apply_color_invert(self, task: Dict) -> Dict:
        """Apply color inversion (9 - color)."""
        def invert_grid(grid):
            return [[(9 - cell) % 10 for cell in row] for row in grid]
        
        return self._apply_grid_transformation(task, invert_grid)
    
    def _apply_color_swap(self, task: Dict, color1: int, color2: int) -> Dict:
        """Swap two specific colors."""
        def swap_grid(grid):
            def swap_color(color):
                if color == color1:
                    return color2
                elif color == color2:
                    return color1
                return color
            return [[swap_color(cell) for cell in row] for row in grid]
        
        return self._apply_grid_transformation(task, swap_grid)
    
    def _apply_grid_transformation(self, task: Dict, transform_func) -> Dict:
        """Apply a grid transformation function to all grids in a task."""
        transformed_task = {}
        
        if 'train' in task:
            transformed_task['train'] = []
            for example in task['train']:
                transformed_example = {}
                if 'input' in example:
                    transformed_example['input'] = transform_func(example['input'])
                if 'output' in example:
                    transformed_example['output'] = transform_func(example['output'])
                transformed_task['train'].append(transformed_example)
        
        if 'test' in task:
            transformed_task['test'] = []
            for example in task['test']:
                transformed_example = {}
                if 'input' in example:
                    transformed_example['input'] = transform_func(example['input'])
                if 'output' in example:
                    transformed_example['output'] = transform_func(example['output'])
                transformed_task['test'].append(transformed_example)
        
        return transformed_task
    
    def _reverse_transformation(self, grid: List[List[int]], transform_info: Dict) -> List[List[int]]:
        """Reverse a transformation that was applied to a grid."""
        if not transform_info or transform_info.get('type') == 'original':
            return grid
        
        transform_type = transform_info.get('type')
        params = transform_info.get('params')
        
        try:
            if transform_type == 'color_shift':
                # Reverse color shift by subtracting the shift amount
                shift_amount = params if params is not None else 0
                reverse_shift = (-shift_amount) % 10
                return self._apply_color_shift_to_grid(grid, reverse_shift)
                
            elif transform_type == 'mirror_horizontal':
                # Horizontal mirror is its own inverse
                return [row[::-1] for row in grid]
                
            elif transform_type == 'mirror_vertical':
                # Vertical mirror is its own inverse
                return grid[::-1]
                
            elif transform_type == 'rotate_90':
                # Reverse 90-degree rotation by rotating 270 degrees (or 3 times 90)
                return self._rotate_grid_90_reverse(grid)
                
            elif transform_type == 'color_invert':
                # Color invert is its own inverse (9 - (9 - x) = x)
                return [[(9 - cell) % 10 for cell in row] for row in grid]
                
            elif transform_type == 'color_swap':
                # Color swap is its own inverse
                if params and len(params) == 2:
                    color1, color2 = params
                    return self._apply_color_swap_to_grid(grid, color1, color2)
                else:
                    return grid
                    
            else:
                debug_print(f"Unknown transformation type for reversal: {transform_type}")
                return grid
                
        except Exception as e:
            debug_print(f"Error reversing transformation {transform_type}: {e}")
            return grid
    
    def _apply_color_shift_to_grid(self, grid: List[List[int]], shift: int) -> List[List[int]]:
        """Apply color shift to a single grid."""
        return [[(cell + shift) % 10 for cell in row] for row in grid]
    
    def _apply_color_swap_to_grid(self, grid: List[List[int]], color1: int, color2: int) -> List[List[int]]:
        """Apply color swap to a single grid."""
        def swap_color(color):
            if color == color1:
                return color2
            elif color == color2:
                return color1
            return color
        return [[swap_color(cell) for cell in row] for row in grid]
    
    def _rotate_grid_90_reverse(self, grid: List[List[int]]) -> List[List[int]]:
        """Reverse a 90-degree clockwise rotation (rotate 270 degrees clockwise)."""
        if not grid:
            return grid
        # Rotate 270 degrees clockwise = 3 times 90 degrees clockwise
        result = grid
        for _ in range(3):
            result = self._rotate_grid_90_clockwise(result)
        return result
    
    def _rotate_grid_90_clockwise(self, grid: List[List[int]]) -> List[List[int]]:
        """Rotate grid 90 degrees clockwise."""
        if not grid:
            return grid
        rows, cols = len(grid), len(grid[0]) if grid else 0
        rotated = [[0] * rows for _ in range(cols)]
        for r in range(rows):
            for c in range(cols):
                rotated[c][rows - 1 - r] = grid[r][c]
        return rotated
    
    def _get_dominant_color(self, grid: List[List[int]]) -> int:
        """Get the most frequent (dominant) color in a grid."""
        if not grid:
            return 0
        
        # Count color frequencies
        color_counts = {}
        for row in grid:
            for cell in row:
                color_counts[cell] = color_counts.get(cell, 0) + 1
        
        # Return the most frequent color, defaulting to 0 if empty
        if not color_counts:
            return 0
        
        return max(color_counts.keys(), key=lambda k: color_counts[k])
    
    def _validate_and_combine_grids(self, grids: List[List[List[int]]], method: str, separator_color: int = 9) -> Tuple[List[List[int]], List[Dict], bool]:
        """
        Generalized grid combination function with comprehensive validation.
        
        Args:
            grids: List of 2D grids to combine
            method: 'horizontal', 'vertical', 'color_separator_horizontal', or 'color_separator_vertical'
            separator_color: Color to use for separators (default: 9)
            
        Returns:
            Tuple of (combined_grid, original_sizes_metadata, success_flag)
        """
        try:
            # Validate inputs
            if not grids or len(grids) < 2:
                debug_print(f"Combine validation failed: Need at least 2 grids, got {len(grids) if grids else 0}")
                return [], [], False
            
            # Filter out empty grids and validate structure
            valid_grids = []
            original_sizes = []
            
            for i, grid in enumerate(grids):
                if not grid or not isinstance(grid, list):
                    debug_print(f"Combine validation failed: Grid {i} is empty or not a list")
                    continue
                    
                if not all(isinstance(row, list) for row in grid):
                    debug_print(f"Combine validation failed: Grid {i} contains non-list rows")
                    continue
                    
                if not all(len(row) > 0 for row in grid):
                    debug_print(f"Combine validation failed: Grid {i} contains empty rows")
                    continue
                    
                # Check for consistent row lengths within each grid
                width = len(grid[0])
                if not all(len(row) == width for row in grid):
                    debug_print(f"Combine validation failed: Grid {i} has inconsistent row lengths")
                    continue
                    
                # Check for reasonable grid size limits
                height = len(grid)
                if width > 100 or height > 100:
                    debug_print(f"Combine validation failed: Grid {i} too large ({width}x{height})")
                    continue
                    
                valid_grids.append(grid)
                original_sizes.append({'width': width, 'height': height})
            
            if len(valid_grids) < 2:
                debug_print(f"Combine validation failed: Only {len(valid_grids)} valid grids after filtering")
                return [], [], False
            
            # Check combined size limits
            if method == 'horizontal':
                total_width = sum(size['width'] for size in original_sizes)
                max_height = max(size['height'] for size in original_sizes)
                if total_width > 200 or max_height > 100:
                    debug_print(f"Combine validation failed: Combined horizontal size too large ({total_width}x{max_height})")
                    return [], [], False
                    
            elif method == 'vertical':
                total_width = sum(size['width'] for size in original_sizes)
                max_height = max(size['height'] for size in original_sizes)
                if total_width > 100 or max_height > 200:
                    debug_print(f"Combine validation failed: Combined vertical size too large ({total_width}x{max_height})")
                    return [], [], False
                    
            elif method == 'color_separator_horizontal':
                max_width = max(size['width'] for size in original_sizes)
                total_height = sum(size['height'] for size in original_sizes) + len(valid_grids) - 1
                if max_width > 100 or total_height > 200:
                    debug_print(f"Combine validation failed: Combined separator horizontal size too large ({max_width}x{total_height})")
                    return [], [], False
                    
            elif method == 'color_separator_vertical':
                max_height = max(size['height'] for size in original_sizes)
                total_width = sum(size['width'] for size in original_sizes) + len(valid_grids) - 1  # Add separator columns
                if total_width > 100 or max_height > 200:
                    debug_print(f"Combine validation failed: Combined separator vertical size too large ({total_width}x{max_height})")
                    return [], [], False
            
            # Perform the actual combination
            if method == 'horizontal':
                combined_grid = self._combine_grids_horizontally_safe(valid_grids)
            elif method == 'vertical':
                combined_grid = self._combine_grids_vertically_safe(valid_grids)
            elif method == 'color_separator_horizontal':
                combined_grid = self._combine_grids_with_separator_safe(valid_grids, separator_color, 'horizontal')
            elif method == 'color_separator_vertical':
                combined_grid = self._combine_grids_with_separator_safe(valid_grids, separator_color, 'vertical')
            else:
                debug_print(f"Combine validation failed: Unknown method '{method}'")
                return [], [], False
            
            # Final validation of combined result
            if not combined_grid or not all(isinstance(row, list) for row in combined_grid):
                debug_print(f"Combine failed: Invalid combined grid structure")
                return [], [], False
                
            if not all(len(row) > 0 for row in combined_grid):
                debug_print(f"Combine failed: Combined grid contains empty rows")
                return [], [], False
                
            # Check combined grid has consistent row lengths
            combined_width = len(combined_grid[0])
            if not all(len(row) == combined_width for row in combined_grid):
                debug_print(f"Combine failed: Combined grid has inconsistent row lengths")
                return [], [], False
            
            return combined_grid, original_sizes, True
            
        except Exception as e:
            debug_print(f"Combine failed with exception: {e}")
            return [], [], False
    
    def _combine_grids_horizontally_safe(self, grids: List[List[List[int]]]) -> List[List[int]]:
        """Safely combine grids horizontally with proper error handling."""
        if not grids:
            return []
        
        max_height = max(len(grid) for grid in grids)
        combined_grid = []
        
        for row_idx in range(max_height):
            combined_row = []
            for grid in grids:
                if row_idx < len(grid):
                    combined_row.extend(grid[row_idx])
                else:
                    # Pad with dominant color if grid is shorter
                    width = len(grid[0]) if grid else 1
                    dominant_color = self._get_dominant_color(grid)
                    combined_row.extend([dominant_color] * width)
            combined_grid.append(combined_row)
        
        return combined_grid
    
    def _combine_grids_vertically_safe(self, grids: List[List[List[int]]]) -> List[List[int]]:
        """Safely combine grids vertically with proper error handling."""
        if not grids:
            return []
        
        max_width = max(len(grid[0]) if grid else 0 for grid in grids)
        combined_grid = []
        
        for grid in grids:
            if grid:
                dominant_color = self._get_dominant_color(grid)
                for row in grid:
                    # Pad row to max width with dominant color if needed
                    if len(row) < max_width:
                        padded_row = row + [dominant_color] * (max_width - len(row))
                    else:
                        padded_row = row
                    combined_grid.append(padded_row)
        
        return combined_grid
    
    def _combine_grids_with_separator_safe(self, grids: List[List[List[int]]], separator_color: int, direction: str = 'horizontal') -> List[List[int]]:
        """Safely combine grids with separators and proper error handling."""
        if not grids:
            return []
        
        if direction == 'horizontal':
            # Horizontal separator (separator rows between grids stacked vertically)
            max_width = max(len(grid[0]) if grid else 0 for grid in grids)
            combined_grid = []
            
            for i, grid in enumerate(grids):
                if i > 0:
                    # Add horizontal separator row
                    separator_row = [separator_color] * max_width
                    combined_grid.append(separator_row)
                
                # Add grid (pad if necessary with dominant color)
                if grid:
                    dominant_color = self._get_dominant_color(grid)
                    for row in grid:
                        if len(row) < max_width:
                            padded_row = row + [dominant_color] * (max_width - len(row))
                        else:
                            padded_row = row
                        combined_grid.append(padded_row)
            
            return combined_grid
        
        elif direction == 'vertical':
            # Vertical separator (separator columns between grids placed side by side)
            max_height = max(len(grid) if grid else 0 for grid in grids)
            combined_grid = []
            
            # Initialize with first grid (padded to max height)
            if grids[0]:
                dominant_color = self._get_dominant_color(grids[0])
                first_grid = grids[0]
                
                # Pad first grid to max height
                for row_idx in range(max_height):
                    if row_idx < len(first_grid):
                        combined_grid.append(first_grid[row_idx][:])
                    else:
                        # Add padding row with dominant color
                        row_width = len(first_grid[0]) if first_grid else 1
                        combined_grid.append([dominant_color] * row_width)
            
            # Add remaining grids with vertical separators
            for grid in grids[1:]:
                if grid:
                    grid_dominant_color = self._get_dominant_color(grid)
                    
                    # Add vertical separator column to each row
                    for row_idx in range(max_height):
                        if row_idx < len(combined_grid):
                            combined_grid[row_idx].append(separator_color)
                        else:
                            combined_grid.append([separator_color])
                    
                    # Add grid content
                    for row_idx in range(max_height):
                        if row_idx < len(grid):
                            combined_grid[row_idx].extend(grid[row_idx])
                        else:
                            # Add padding with grid's dominant color
                            grid_width = len(grid[0]) if grid else 1
                            combined_grid[row_idx].extend([grid_dominant_color] * grid_width)
            
            return combined_grid
        
        else:
            # Default to horizontal if unknown direction
            return self._combine_grids_with_separator_safe(grids, separator_color, 'horizontal')
    
    def _split_combined_grid(self, combined_grid: List[List[int]], method: str, original_sizes: List[Dict], separator_color: int = 9) -> Tuple[List[List[List[int]]], bool]:
        """
        Split a combined grid back into constituent parts for multi-task inference.
        
        Args:
            combined_grid: The combined grid to split
            method: How it was combined ('horizontal', 'vertical', 'color_separator_horizontal', 'color_separator_vertical')
            original_sizes: List of dicts with 'width' and 'height' keys
            separator_color: Color used for separators
            
        Returns:
            Tuple of (list_of_split_grids, success_flag)
        """
        try:
            if not combined_grid or not original_sizes:
                debug_print("Split failed: Empty combined grid or missing size metadata")
                return [], False
            
            if method == 'horizontal':
                return self._split_grid_horizontally_safe(combined_grid, original_sizes)
            elif method == 'vertical':
                return self._split_grid_vertically_safe(combined_grid, original_sizes)
            elif method == 'color_separator_horizontal':
                return self._split_grid_with_separator_safe(combined_grid, original_sizes, separator_color, 'horizontal')
            elif method == 'color_separator_vertical':
                return self._split_grid_with_separator_safe(combined_grid, original_sizes, separator_color, 'vertical')
            else:
                debug_print(f"Split failed: Unknown method '{method}'")
                return [], False
                
        except Exception as e:
            debug_print(f"Split failed with exception: {e}")
            return [], False
    
    def _split_grid_horizontally_safe(self, grid: List[List[int]], original_sizes: List[Dict]) -> Tuple[List[List[List[int]]], bool]:
        """Split horizontally combined grid back into parts."""
        if not original_sizes:
            return [], False
        
        split_grids = []
        col_offset = 0
        
        for size_info in original_sizes:
            width = size_info.get('width', 0)
            if width <= 0:
                debug_print(f"Split horizontal failed: Invalid width {width}")
                return [], False
                
            part_grid = []
            for row in grid:
                if col_offset + width <= len(row):
                    part_row = row[col_offset:col_offset + width]
                    part_grid.append(part_row)
                else:
                    debug_print(f"Split horizontal failed: Not enough columns at offset {col_offset}, width {width}")
                    return [], False
                    
            if len(part_grid) != len(grid):
                debug_print(f"Split horizontal failed: Inconsistent grid height")
                return [], False
                
            split_grids.append(part_grid)
            col_offset += width
        
        debug_print(f"Successfully split horizontally into {len(split_grids)} grids")
        return split_grids, True
    
    def _split_grid_vertically_safe(self, grid: List[List[int]], original_sizes: List[Dict]) -> Tuple[List[List[List[int]]], bool]:
        """Split vertically combined grid back into parts."""
        if not original_sizes:
            return [], False
        
        split_grids = []
        row_offset = 0
        
        for size_info in original_sizes:
            height = size_info.get('height', 0)
            if height <= 0:
                debug_print(f"Split vertical failed: Invalid height {height}")
                return [], False
                
            if row_offset + height <= len(grid):
                part_grid = grid[row_offset:row_offset + height]
                split_grids.append(part_grid)
                row_offset += height
            else:
                debug_print(f"Split vertical failed: Not enough rows at offset {row_offset}, height {height}")
                return [], False
        
        debug_print(f"Successfully split vertically into {len(split_grids)} grids")
        return split_grids, True
    
    def _split_grid_with_separator_safe(self, grid: List[List[int]], original_sizes: List[Dict], separator_color: int, direction: str = 'horizontal') -> Tuple[List[List[List[int]]], bool]:
        """Split grid that was combined with color separators."""
        if not original_sizes:
            return [], False
        
        if direction == 'horizontal':
            # Split horizontal separators (grids were stacked vertically with separator rows)
            split_grids = []
            row_offset = 0
            
            for i, size_info in enumerate(original_sizes):
                if i > 0:
                    # Skip separator row
                    if row_offset >= len(grid):
                        debug_print(f"Split separator failed: Not enough rows for separator at {row_offset}")
                        return [], False
                    # Verify it's actually a separator row
                    separator_row = grid[row_offset]
                    if not all(cell == separator_color for cell in separator_row):
                        debug_print(f"Split separator warning: Row {row_offset} doesn't match separator color {separator_color}")
                    row_offset += 1
                
                height = size_info.get('height', 0)
                if height <= 0:
                    debug_print(f"Split separator failed: Invalid height {height}")
                    return [], False
                    
                if row_offset + height <= len(grid):
                    part_grid = grid[row_offset:row_offset + height]
                    split_grids.append(part_grid)
                    row_offset += height
                else:
                    debug_print(f"Split separator failed: Not enough rows at offset {row_offset}, height {height}")
                    return [], False
            
            debug_print(f"Successfully split horizontal separator grid into {len(split_grids)} grids")
            return split_grids, True
            
        elif direction == 'vertical':
            # Split vertical separators (grids were placed side by side with separator columns)
            split_grids = []
            col_offset = 0
            
            for i, size_info in enumerate(original_sizes):
                if i > 0:
                    # Skip separator column
                    if col_offset >= len(grid[0]) if grid else 0:
                        debug_print(f"Split separator failed: Not enough columns for separator at {col_offset}")
                        return [], False
                    # Verify it's actually a separator column
                    for row in grid:
                        if col_offset < len(row) and row[col_offset] != separator_color:
                            debug_print(f"Split separator warning: Column {col_offset} doesn't match separator color {separator_color}")
                            break
                    col_offset += 1
                
                width = size_info.get('width', 0)
                if width <= 0:
                    debug_print(f"Split separator failed: Invalid width {width}")
                    return [], False
                    
                if col_offset + width <= len(grid[0]) if grid else 0:
                    part_grid = []
                    for row in grid:
                        part_row = row[col_offset:col_offset + width]
                        part_grid.append(part_row)
                    split_grids.append(part_grid)
                    col_offset += width
                else:
                    debug_print(f"Split separator failed: Not enough columns at offset {col_offset}, width {width}")
                    return [], False
            
            debug_print(f"Successfully split vertical separator grid into {len(split_grids)} grids")
            return split_grids, True
        
        else:
            debug_print(f"Split separator failed: Unknown direction '{direction}'")
            return [], False
        


class AugmentationManager:
    """Manager for all augmentation types with flexible configuration."""
    
    def __init__(self):
        # Get swap probability from config
        swap_prob = AUGMENTATION_CONFIG.get('input_output_swap', {}).get('swap_probability', 0.5)
        
        self.augmentations = {
            'geometric': GeometricAugmentation(),
            'color': ColorAugmentation(),
            'geometric_color': CombinedAugmentation(),
            'order': OrderAugmentation(),
            'noise': NoiseAugmentation(),
            'crop': CropAugmentation(),
            'duplicate': DuplicateAugmentation(),
            'mixup': MixupAugmentation(),
            'input_output_swap': InputOutputSwapAugmentation(swap_prob),
            'combine': CombineAugmentation()
        }
    
    def get_augmentations_for_use_case(self, use_case: str) -> List[AugmentationBase]:
        """Get enabled augmentations for a specific use case (ttt or inference)."""
        enabled_augs = []
        
        for aug_name, aug_config in AUGMENTATION_CONFIG.items():
            if not aug_config.get('enabled', False):
                continue
            
            use_key = f'use_for_{use_case}'
            if not aug_config.get(use_key, False):
                continue
            
            if aug_name in self.augmentations:
                enabled_augs.append(self.augmentations[aug_name])
        
        return enabled_augs
    
    def set_task_pool_for_mixup(self, tasks: List[Dict]):
        """Set the task pool for mixup augmentation."""
        if 'mixup' in self.augmentations:
            self.augmentations['mixup'].set_task_pool(tasks)
    
    def generate_augmentations(self, task: Dict, num_augmentations: int, use_case: str, task_pool: Optional[List[Dict]] = None) -> Tuple[List[Dict], List[Dict], Dict]:
        """
        Generate augmentations for a task based on use case.
        
        Args:
            task: Original ARC task
            num_augmentations: Total number of augmentations to generate
            use_case: 'ttt' or 'inference'
            task_pool: Optional pool of tasks for mixup augmentation
        
        Returns:
            Tuple of (augmented_tasks, decoder_descriptions, statistics)
        """
        
        # Initialize statistics tracking
        stats = {
            'total_requested': num_augmentations,
            'total_generated': 0,
            'successful': 0,
            'failed': 0,
            'by_type': {}
        }
        
        # Set task pool for mixup if provided
        if task_pool:
            self.set_task_pool_for_mixup(task_pool)
        enabled_augs = self.get_augmentations_for_use_case(use_case)
        
        if not enabled_augs:
            debug_print(f"No augmentations enabled for use case: {use_case}")
            return [], [], stats
        
        # Calculate weights
        weights = []
        for aug in enabled_augs:
            config = AUGMENTATION_CONFIG.get(aug.name, {})
            weights.append(config.get('weight', 1.0))
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        else:
            weights = [1.0 / len(enabled_augs)] * len(enabled_augs)
        
        # Distribute augmentations across types
        aug_counts = self._distribute_augmentations(num_augmentations, weights)
        
        all_augmented_tasks = []
        all_decoder_descriptions = []
        
        for aug, count in zip(enabled_augs, aug_counts):
            if count > 0:
                aug_stats = {
                    'requested': count,
                    'generated': 0,
                    'failed': 0
                }
                
                try:
                    aug_tasks, aug_decoders = aug.augment(task, count)
                    aug_stats['generated'] = len(aug_tasks)
                    stats['successful'] += len(aug_tasks)
                    all_augmented_tasks.extend(aug_tasks)
                    all_decoder_descriptions.extend(aug_decoders)
                except Exception as e:
                    debug_print(f"Error in {aug.name} augmentation: {e}")
                    aug_stats['failed'] = count
                    stats['failed'] += count
                    continue
                
                stats['by_type'][aug.name] = aug_stats
        
        stats['total_generated'] = len(all_augmented_tasks)
        
        
        # Shuffle results
        combined = list(zip(all_augmented_tasks, all_decoder_descriptions))
        shuffle(combined)
        
        if combined:
            tasks, decoders = zip(*combined)
            return list(tasks), list(decoders), stats
        else:
            return [], [], stats
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Apply appropriate decoder based on type."""
        decoder_type = decoder_desc.get('type', 'geometric')
        
        if decoder_type in self.augmentations:
            return self.augmentations[decoder_type].apply_decoder(grid, decoder_desc)
        else:
            debug_print(f"Unknown decoder type: {decoder_type}")
            return grid
    
    def _distribute_augmentations(self, total: int, weights: List[float]) -> List[int]:
        """Distribute total augmentations across types based on weights."""
        if not weights:
            return []
        
        # Calculate base counts
        counts = [int(total * w) for w in weights]
        
        # Distribute remainder
        remainder = total - sum(counts)
        for i in range(remainder):
            counts[i % len(counts)] += 1
        
        return counts


# Backward compatibility functions
def get_n_augs_flexible(task: Dict, n: int, use_case: str = 'inference', task_pool: Optional[List[Dict]] = None) -> Tuple[List[Dict], List[Dict], Dict]:
    """
    Flexible replacement for the original get_n_augs function.
    
    Args:
        task: Original ARC task
        n: Number of augmentations to generate
        use_case: 'ttt' or 'inference'
        task_pool: Optional pool of tasks for mixup augmentation
    
    Returns:
        Tuple of (augmented_tasks, decoder_descriptions, statistics)
    """
    manager = AugmentationManager()
    return manager.generate_augmentations(task, n, use_case, task_pool)


def apply_decoder_description_flexible(grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
    """
    Flexible replacement for the original apply_decoder_description function.
    """
    manager = AugmentationManager()
    return manager.apply_decoder(grid, decoder_desc)
