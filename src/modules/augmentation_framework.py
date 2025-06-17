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
                # Create exact copy of the task
                augmented_task = {
                    'train': [ex.copy() for ex in task.get('train', [])],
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
            # Ensure grids have same dimensions
            if len(grid1) != len(grid2) or len(grid1[0]) != len(grid2[0]):
                # Crop to smaller size
                min_height = min(len(grid1), len(grid2))
                min_width = min(len(grid1[0]), len(grid2[0]))
                grid1 = [row[:min_width] for row in grid1[:min_height]]
                grid2 = [row[:min_width] for row in grid2[:min_height]]
            
            mixed_grid = []
            for row1, row2 in zip(grid1, grid2):
                mixed_row = [(val1 + val2) % 10 for val1, val2 in zip(row1, row2)]
                mixed_grid.append(mixed_row)
            
            return mixed_grid
        except Exception as e:
            debug_print(f"Error mixing grids: {e}")
            return None
    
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
        
        debug_print(f"CombinedAugmentation.augment called with num_variants={num_variants}")
        debug_print(f"  Task has {len(train_examples)} train examples, {len(test_examples)} test examples")
        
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
        
        debug_print(f"  Task symbols: {task_symbols}, generated {len(color_maps)} color maps")
        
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
                    debug_print(f"  Skipping augmentation {i}: transformed_train={len(transformed_train) if transformed_train else 0}, test_valid={is_grid(test_input_transformed)}")
                    continue
                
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
                debug_print(f"  Successfully generated augmentation {i+1}/{num_variants}")
                
            except Exception as e:
                debug_print(f"Error in combined augmentation {i}: {e}")
                continue
        
        debug_print(f"CombinedAugmentation.augment completed: {len(augmented_tasks)}/{num_variants} augmentations generated")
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
    
    def augment(self, task: Dict, num_variants: int) -> Tuple[List[Dict], List[Dict]]:
        """Generate combine augmentations by merging multiple tasks."""
        debug_print(f"CombineAugmentation.augment called with num_variants={num_variants}")
        
        if not self._validate_task(task):
            debug_print(f"  Task validation failed for combine augmentation")
            return [], []
        
        # For now, create synthetic combined tasks by duplicating and transforming the current task
        # In a full implementation, this would access a task pool to actually combine different tasks
        augmented_tasks = []
        decoder_descriptions = []
        
        config = AUGMENTATION_CONFIG.get('combine', {})
        max_combine = config.get('max_tasks_to_combine', 3)
        methods = config.get('test_board_combination_methods', ['horizontal', 'vertical'])
        
        debug_print(f"  Combine config: max_combine={max_combine}, methods={methods}")
        
        for i in range(num_variants):
            try:
                # For demonstration, create a "combined" task by duplicating current task
                method = choice(methods)
                num_to_combine = randint(2, min(max_combine, 3))
                
                debug_print(f"  Creating variant {i+1}: method={method}, num_to_combine={num_to_combine}")
                
                combined_task, original_sizes = self._create_combined_task(task, num_to_combine, method)
                
                decoder_desc = {
                    'type': 'combine',
                    'method': method,
                    'num_combined': num_to_combine,
                    'original_sizes': original_sizes,
                    'separator_color': 9 if method == 'color_separator' else None
                }
                
                augmented_tasks.append(combined_task)
                decoder_descriptions.append(decoder_desc)
                
                debug_print(f"  Successfully generated combine variant {i+1}")
                
            except Exception as e:
                debug_print(f"Error in combine augmentation {i}: {e}")
                continue
        
        debug_print(f"CombineAugmentation.augment completed: {len(augmented_tasks)}/{num_variants} augmentations generated")
        return augmented_tasks, decoder_descriptions
    
    def apply_decoder(self, grid: List[List[int]], decoder_desc: Dict) -> List[List[int]]:
        """Split the combined output back into constituent parts."""
        try:
            method = decoder_desc.get('method', 'horizontal')
            original_sizes = decoder_desc.get('original_sizes', [])
            
            debug_print(f"Applying combine decoder: method={method}, sizes={original_sizes}")
            
            if method == 'horizontal':
                return self._split_grid_horizontally(grid, original_sizes)
            elif method == 'vertical':
                return self._split_grid_vertically(grid, original_sizes)
            elif method == 'color_separator':
                return self._split_grid_with_separator(grid, original_sizes)
            
            debug_print(f"Unknown combine method: {method}")
            return grid
            
        except Exception as e:
            debug_print(f"Error applying combine decoder: {e}")
            return grid
    
    def _validate_task(self, task: Dict) -> bool:
        """Validate task structure for combine augmentation."""
        train_examples = task.get('train', [])
        test_examples = task.get('test', [])
        return (
            isinstance(train_examples, list) and len(train_examples) > 0 and
            isinstance(test_examples, list) and len(test_examples) > 0 and
            'input' in test_examples[0] and is_grid(test_examples[0]['input'])
        )
    
    def _create_combined_task(self, task: Dict, num_to_combine: int, method: str) -> Tuple[Dict, List[Dict]]:
        """Create a synthetic combined task by replicating the current task."""
        # For simplicity, we'll create variations of the same task and combine them
        # In a real implementation, this would combine different tasks from a task pool
        
        original_train = task.get('train', [])
        original_test = task.get('test', [{}])[0].get('input', [])
        
        # Create multiple variations by applying different simple transformations
        tasks_to_combine = []
        original_sizes = []
        
        for i in range(num_to_combine):
            # Create a variation (for demo, just use the original or apply simple transform)
            if i == 0:
                variant_task = task.copy()
            else:
                # Create simple variation by rotating or mirroring
                variant_task = self._create_task_variant(task, i)
            
            tasks_to_combine.append(variant_task)
            
            # Store original test input size for decoder
            test_input = variant_task.get('test', [{}])[0].get('input', [])
            if test_input:
                original_sizes.append({
                    'width': len(test_input[0]) if test_input else 1,
                    'height': len(test_input)
                })
        
        # Combine all training examples WITHOUT combining their boards
        # Just merge all training pairs from different tasks
        combined_train = []
        for variant_task in tasks_to_combine:
            combined_train.extend(variant_task.get('train', []))
        
        # Combine test boards based on method
        test_boards = [variant.get('test', [{}])[0].get('input', []) for variant in tasks_to_combine]
        
        if method == 'horizontal':
            combined_test_input = self._combine_grids_horizontally(test_boards)
        elif method == 'vertical':
            combined_test_input = self._combine_grids_vertically(test_boards)
        elif method == 'color_separator':
            combined_test_input = self._combine_grids_with_separator(test_boards)
        else:
            combined_test_input = self._combine_grids_horizontally(test_boards)  # fallback
        
        # For combined tasks, we also need to create combined test outputs 
        # This is needed when TTT does leave-one-out on training examples that have both input and output
        # We need to add training examples that have combined input-output pairs
        
        # Create combined training pairs where we combine inputs and outputs
        if len(tasks_to_combine) > 1:
            min_train_examples = min(len(variant.get('train', [])) for variant in tasks_to_combine)
            
            for i in range(min_train_examples):
                # Get the i-th training example from each variant
                input_grids_to_combine = []
                output_grids_to_combine = []
                
                for variant_task in tasks_to_combine:
                    train_examples = variant_task.get('train', [])
                    if i < len(train_examples):
                        input_grids_to_combine.append(train_examples[i].get('input', []))
                        output_grids_to_combine.append(train_examples[i].get('output', []))
                
                # Combine the inputs and outputs using the same method
                if input_grids_to_combine and output_grids_to_combine:
                    if method == 'horizontal':
                        combined_input = self._combine_grids_horizontally(input_grids_to_combine)
                        combined_output = self._combine_grids_horizontally(output_grids_to_combine)
                    elif method == 'vertical':
                        combined_input = self._combine_grids_vertically(input_grids_to_combine)
                        combined_output = self._combine_grids_vertically(output_grids_to_combine)
                    elif method == 'color_separator':
                        combined_input = self._combine_grids_with_separator(input_grids_to_combine)
                        combined_output = self._combine_grids_with_separator(output_grids_to_combine)
                    else:
                        combined_input = self._combine_grids_horizontally(input_grids_to_combine)
                        combined_output = self._combine_grids_horizontally(output_grids_to_combine)
                    
                    # Add this combined training pair
                    combined_train.append({
                        'input': combined_input,
                        'output': combined_output
                    })
        
        # Shuffle the training pairs after combining as requested
        shuffle(combined_train)
        
        combined_task = {
            'train': combined_train,
            'test': [{'input': combined_test_input}]
        }
        
        return combined_task, original_sizes
    
    def _create_task_variant(self, task: Dict, variant_index: int) -> Dict:
        """Create a simple variant of the task for demonstration."""
        # For simplicity, just apply a basic transformation or return original
        # In a real implementation, this would be a different task entirely
        import copy
        variant = copy.deepcopy(task)
        
        # Apply a simple color shift for variety
        if variant_index == 1:
            # Shift colors by 1 (simple demo transformation)
            variant = self._apply_color_shift(variant, 1)
        elif variant_index == 2:
            # Shift colors by 2
            variant = self._apply_color_shift(variant, 2)
        
        return variant
    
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
    
    def _combine_grids_horizontally(self, grids: List[List[List[int]]]) -> List[List[int]]:
        """Combine grids side by side."""
        if not grids:
            return []
        
        max_height = max(len(grid) for grid in grids if grid)
        combined_grid = []
        
        for row_idx in range(max_height):
            combined_row = []
            for grid in grids:
                if grid and row_idx < len(grid):
                    combined_row.extend(grid[row_idx])
                else:
                    # Pad with zeros if grid is shorter
                    width = len(grid[0]) if grid else 1
                    combined_row.extend([0] * width)
            combined_grid.append(combined_row)
        
        return combined_grid
    
    def _combine_grids_vertically(self, grids: List[List[List[int]]]) -> List[List[int]]:
        """Stack grids on top of each other."""
        combined_grid = []
        for grid in grids:
            if grid:
                combined_grid.extend(grid)
        return combined_grid
    
    def _combine_grids_with_separator(self, grids: List[List[List[int]]], separator_color: int = 9) -> List[List[int]]:
        """Combine grids with colored separator lines."""
        if not grids:
            return []
        
        combined_grid = []
        max_width = max(len(grid[0]) if grid else 0 for grid in grids)
        
        for i, grid in enumerate(grids):
            if i > 0:
                # Add horizontal separator
                separator_row = [separator_color] * max_width
                combined_grid.append(separator_row)
            
            # Add grid (pad if necessary)
            if grid:
                for row in grid:
                    padded_row = row + [0] * (max_width - len(row)) if len(row) < max_width else row
                    combined_grid.append(padded_row)
        
        return combined_grid
    
    def _split_grid_horizontally(self, grid: List[List[int]], original_sizes: List[Dict]) -> List[List[int]]:
        """Split horizontally combined grid back into parts."""
        if not original_sizes:
            return grid
        
        # Return the first part (could be extended to return all parts)
        first_width = original_sizes[0].get('width', 1)
        split_grid = []
        
        for row in grid:
            if len(row) >= first_width:
                split_grid.append(row[:first_width])
        
        return split_grid if split_grid else grid
    
    def _split_grid_vertically(self, grid: List[List[int]], original_sizes: List[Dict]) -> List[List[int]]:
        """Split vertically combined grid back into parts.""" 
        if not original_sizes:
            return grid
        
        # Return the first part
        first_height = original_sizes[0].get('height', 1)
        return grid[:first_height] if len(grid) >= first_height else grid
    
    def _split_grid_with_separator(self, grid: List[List[int]], original_sizes: List[Dict], separator_color: int = 9) -> List[List[int]]:
        """Split grid that was combined with color separators."""
        if not original_sizes:
            return grid
        
        # Find separator rows and split
        first_height = original_sizes[0].get('height', 1)
        return grid[:first_height] if len(grid) >= first_height else grid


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
        debug_print(f"AugmentationManager.generate_augmentations called: num={num_augmentations}, use_case={use_case}")
        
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
        
        debug_print(f"  Enabled augmentations for {use_case}: {[aug.name for aug in enabled_augs]}")
        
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
        
        debug_print(f"AugmentationManager.generate_augmentations completed: {len(all_augmented_tasks)} total augmentations generated")
        debug_print(f"  Statistics: {stats}")
        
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