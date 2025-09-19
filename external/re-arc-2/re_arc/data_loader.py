"""Module for loading ARC dataset and providing bucketed data loaders."""

import json
import random
import os
import time
from typing import Dict, Any, List, Optional

from . import generators
from . import verifiers
from . import generators_eval
from . import verifiers_eval
from .utils import is_grid


class DataLoader:
    """
    DataLoader for RE-ARC that provides puzzles with train/test structure.
    """
    
    def __init__(self, include: List[str] = None, exclude: List[str] = None,
                 augment: bool = False, seed: Optional[int] = None, 
                 diff_lb: float = 0, diff_ub: float = 1, warn_threshold: float = 0.15,
                 shuffle: bool = True, use_generators: bool = True, max_gridsize: int = 30,
                 min_examples_per_puzzle: int = 2, max_examples_per_puzzle: int = 4,
                 train_only: bool = False, batch_size: int = 1):
        """
        Initialize DataLoader.
        
        Args:
            include: List of datasets to include. Cannot be used together with exclude.
                    Available datasets: "ARC-1 train", "ARC-1 eval", "ARC-2 train", "ARC-2 eval"
            exclude: List of datasets to exclude. Cannot be used together with include.
                    If both include and exclude are None, all datasets except ARC-2 eval are loaded.
            augment: Whether to apply augmentations during sampling
            seed: Random seed for reproducibility
            diff_lb: Lower bound for difficulty when generating new puzzles
            diff_ub: Upper bound for difficulty when generating new puzzles
            warn_threshold: Warning threshold for time spent in DataLoader (default 0.15 = 15%)
            shuffle: Whether to shuffle puzzles and training/test examples (default True)
            use_generators: Whether to use generators to create new puzzle variants (default True)
            max_gridsize: Maximum allowed grid size (rows or columns). Puzzles with grids larger than this are filtered out (default 30)
            min_examples_per_puzzle: Minimum number of training examples per puzzle when augment=True. Combined with max_examples_per_puzzle to randomly sample between min and max training examples, plus 1 test example (default 2)
            max_examples_per_puzzle: Maximum number of training examples per puzzle. When augment=True, randomly samples between min and max training examples from all available examples, plus 1 test example. When augment=False, limits total examples and splits into train/test (default 3)
            train_only: If True, ignores original test examples and constructs both train and test examples from the training set. Useful for TTFT (Test Time Fine-Tuning) optimization (default False)
            batch_size: Number of puzzles to return per batch (default 1)
            
        """
        # Validate that include and exclude are not both specified
        if include is not None and exclude is not None:
            raise ValueError("Cannot specify both 'include' and 'exclude' parameters. Use one or the other.")
            
        # Validate that train_only requires use_generators=False
        if train_only and use_generators:
            raise ValueError("train_only=True requires use_generators=False as it assumes no generators for TTFT.")
            
        self.include = include
        self.exclude = exclude
        
        # Define all available datasets
        all_core_datasets = ["ARC-1 train", "ARC-1 eval", "ARC-2 train", "ARC-2 eval"]
        all_additional_datasets = [
            "1D-ARC", "arc_1d", "ARC_synthetic_extend", "arc-community", 
            "arc-dataset-diva", "arc-dataset-tama", "ARC-Heavy", "ConceptARC", 
            "dbigham", "IPARC", "Mini-ARC", "nosound", "PQA", 
            "Sequence_ARC", "Sort-of-ARC", "synth_riddles"
        ]
        all_datasets = all_core_datasets + all_additional_datasets
        
        # Determine which datasets to load
        if self.include is not None:
            # Load only specified datasets
            self.datasets_to_load = [name for name in self.include if name in all_datasets]
            
            # Validate requested datasets
            invalid_datasets = [name for name in self.include if name not in all_datasets]
            if invalid_datasets:
                raise ValueError(f"Unknown datasets requested: {invalid_datasets}. Available datasets: {all_datasets}")
        elif self.exclude is not None:
            # Load all datasets except excluded ones
            self.datasets_to_load = [name for name in all_datasets if name not in self.exclude]
            
            # Validate excluded datasets
            invalid_datasets = [name for name in self.exclude if name not in all_datasets]
            if invalid_datasets:
                raise ValueError(f"Unknown datasets to exclude: {invalid_datasets}. Available datasets: {all_datasets}")
        else:
            # Default behavior: load all datasets
            self.datasets_to_load = all_datasets
        
        self.augment = augment
        self.shuffle = shuffle
        self.use_generators = use_generators
        self.diff_lb = diff_lb
        self.diff_ub = diff_ub
        self.warn_threshold = warn_threshold
        self.max_gridsize = max_gridsize
        self.min_examples_per_puzzle = min_examples_per_puzzle
        self.max_examples_per_puzzle = max_examples_per_puzzle
        self.train_only = train_only
        self.batch_size = batch_size
        
        
        # Timing tracking
        self.total_time_inside = 0.0
        self.total_time_outside = 0.0
        self.last_call_time = None
        self.call_count = 0
        
        # Rolling window for timing checks (last 100 calls)
        self.recent_inside_times = []
        self.recent_outside_times = []
        self.window_size = 100
        
        if seed is not None:
            random.seed(seed)
        
        # Load ARC datasets directly
        self.arc_data = self._load_arc_datasets()
        
        # Filter puzzles by grid size
        self.arc_data = self._filter_by_gridsize(self.arc_data)
        
        # Load generators and verifiers
        self.generators_mapper = self._get_generators() 
        self.verifiers_mapper = self._get_verifiers()
        
        # All puzzle IDs for epoch-based iteration
        self.all_puzzle_ids = list(self.arc_data.keys())
        
        # Separate puzzles by type for logging
        generatable_puzzles = set(self.generators_mapper.keys()) & set(self.verifiers_mapper.keys()) & set(self.arc_data.keys())
        generator_puzzle_ids = list(generatable_puzzles)
        original_puzzle_ids = list(set(self.arc_data.keys()) - set(self.generators_mapper.keys()))
        
        add = 0
        if self.use_generators:
            print(f"Loaded {len(generator_puzzle_ids)} puzzles with generators.")
        else:
            add = len(generator_puzzle_ids)

        print(f"Loaded {len(original_puzzle_ids)+add} original-only puzzles.")
        
        # Epoch management
        self.current_epoch_puzzles = []
        self.current_index = 0
        self.reset()
        
        # Start timing
        self.last_call_time = time.time()

    def __len__(self):
        """Return the total number of batches in the dataset."""
        return (len(self.all_puzzle_ids) + self.batch_size - 1) // self.batch_size
        
    def _load_arc_datasets(self) -> dict:
        """
        Load ARC datasets based on include parameter.
        
        Returns:
            Dictionary mapping puzzle IDs to puzzle data
        """
        # Find data directory
        import re_arc
        import sys
        package_dir = os.path.dirname(re_arc.__file__)
        
        data_locations = [
            os.path.join(package_dir, "..", "data"),  # Development
            os.path.join(sys.prefix, "data"),         # Installed
        ]
        
        data_dir = next((loc for loc in data_locations if os.path.exists(loc)), None)
        assert data_dir, f"Data directory not found. For development: git submodule update --init --recursive"
        arc_data = {}
        
        # Define available datasets
        self.available_datasets = {
            "ARC-1 train": ("arc-agi-1_training_challenges.json", "arc-agi-1_training_solutions.json"),
            "ARC-1 eval": ("arc-agi-1_evaluation_challenges.json", "arc-agi-1_evaluation_solutions.json"),  
            "ARC-2 train": ("arc-agi-2_training_challenges.json", "arc-agi-2_training_solutions.json"),
            "ARC-2 eval": ("arc-agi-2_evaluation_challenges.json", "arc-agi-2_evaluation_solutions.json"),
        }
        
        # Load core datasets from the datasets_to_load list
        core_datasets_to_load = [name for name in self.datasets_to_load if name in self.available_datasets]
        additional_datasets_to_load = [name for name in self.datasets_to_load if name not in self.available_datasets]
        
        # Load excluded puzzle IDs from exclude datasets
        excluded_puzzle_ids = set()
        if self.exclude is not None:
            excluded_datasets = [name for name in self.exclude if name in self.available_datasets]
            for dataset_name in excluded_datasets:
                challenges_file, _ = self.available_datasets[dataset_name]
                challenges_path = os.path.join(data_dir, challenges_file)
                if os.path.exists(challenges_path):
                    with open(challenges_path, 'r') as f:
                        challenges = json.load(f)
                    excluded_puzzle_ids.update(challenges.keys())
        
        for dataset_name in core_datasets_to_load:
            challenges_file, solutions_file = self.available_datasets[dataset_name]
            
            challenges_path = os.path.join(data_dir, challenges_file)
            solutions_path = os.path.join(data_dir, solutions_file)
            
            if not os.path.exists(challenges_path) or not os.path.exists(solutions_path):
                print(f"  Warning: Files not found for {dataset_name}")
                continue
            
            # Load challenges
            with open(challenges_path, 'r') as f:
                challenges = json.load(f)
            
            # Load solutions
            with open(solutions_path, 'r') as f:
                solutions = json.load(f)
            
            # Merge into arc_data, excluding specific puzzle IDs
            loaded_count = 0
            excluded_count = 0
            for puzzle_id in challenges:
                # Skip if this puzzle ID is in the excluded set
                if puzzle_id in excluded_puzzle_ids:
                    excluded_count += 1
                    continue
                    
                if puzzle_id not in arc_data:
                    arc_data[puzzle_id] = challenges[puzzle_id].copy()
                    
                    # Add solutions to test cases
                    if puzzle_id in solutions:
                        for i, test_case in enumerate(arc_data[puzzle_id]['test']):
                            if i < len(solutions[puzzle_id]):
                                test_case['output'] = solutions[puzzle_id][i]
                    loaded_count += 1
            if loaded_count > 0:
                if excluded_count > 0:
                    print(f"Loaded {loaded_count} puzzles from {dataset_name} (excluded {excluded_count})")
                else:
                    print(f"Loaded {loaded_count} puzzles from {dataset_name}")
        
        # Load additional datasets from the datasets_to_load list
        if additional_datasets_to_load:
            additional_dir = os.path.join(data_dir, "arc-dataset-collection", "dataset")
            assert os.path.exists(additional_dir), f"Additional datasets directory not found: {additional_dir}. Required for datasets: {additional_datasets_to_load}"
            loaded_additional = self._load_specific_additional_datasets(additional_dir, additional_datasets_to_load, excluded_puzzle_ids)
            arc_data.update(loaded_additional)
        
        print(f"Total unique puzzles loaded: {len(arc_data)}")
        return arc_data
        
    def _load_specific_additional_datasets(self, dataset_collection_dir: str, datasets_to_load: List[str], excluded_puzzle_ids: set) -> dict:
        """Load specific additional datasets from arc-dataset-collection/dataset directory."""
        additional_data = {}
        
        # Only scan for specified dataset directories
        available_datasets = os.listdir(dataset_collection_dir)
        for dataset_name in datasets_to_load:
            if dataset_name not in available_datasets:
                print(f"Warning: Requested dataset '{dataset_name}' not found in {dataset_collection_dir}")
                continue
            dataset_path = os.path.join(dataset_collection_dir, dataset_name)
            data_subdir = os.path.join(dataset_path, "data")
            
            if not os.path.isdir(dataset_path):
                continue
                
            if not os.path.exists(data_subdir):
                continue
                
            loaded_count = 0
            
            # Look for JSON files in the data subdirectory and its subdirectories
            json_files = []
            
            # First check if there are JSON files directly in data/
            direct_json_files = [f for f in os.listdir(data_subdir) if f.endswith('.json')]
            if direct_json_files:
                json_files.extend([(data_subdir, f) for f in direct_json_files])
            else:
                # Look in subdirectories of data/
                for subdir_name in os.listdir(data_subdir):
                    subdir_path = os.path.join(data_subdir, subdir_name)
                    if os.path.isdir(subdir_path):
                        subdir_json_files = [f for f in os.listdir(subdir_path) if f.endswith('.json')]
                        if subdir_json_files:
                            json_files.extend([(subdir_path, f) for f in subdir_json_files])
            
            if not json_files:
                continue
                
            for subdir_path, filename in json_files:
                filepath = os.path.join(subdir_path, filename)
                
                with open(filepath, 'r') as f:
                    dataset_content = json.load(f)
                    
                assert isinstance(dataset_content, dict), f"Dataset file {filepath} does not contain a dictionary"
                    
                # Check if this is a single puzzle file or collection of puzzles
                if 'train' in dataset_content and 'test' in dataset_content:
                    # Single puzzle file
                    puzzle_id = f"{dataset_name}_{filename[:-5]}"
                    if puzzle_id not in excluded_puzzle_ids:
                        additional_data[puzzle_id] = dataset_content
                        loaded_count += 1
                else:
                    # Collection of puzzles
                    for puzzle_id, puzzle_data in dataset_content.items():
                        if (puzzle_id not in excluded_puzzle_ids and 
                            isinstance(puzzle_data, dict) and
                            'train' in puzzle_data and 'test' in puzzle_data):
                            additional_data[puzzle_id] = puzzle_data
                            loaded_count += 1
            
            if loaded_count > 0:
                print(f"Loaded {loaded_count} puzzles from {dataset_name}")
        
        return additional_data
    
    def _filter_by_gridsize(self, arc_data: dict) -> dict:
        """Filter puzzles by maximum grid size."""
        if self.max_gridsize is None:
            return arc_data
            
        filtered_data = {}
        original_count = len(arc_data)
        filtered_count = 0
        
        for puzzle_id, puzzle_data in arc_data.items():
            if self._puzzle_meets_gridsize_requirement(puzzle_data):
                filtered_data[puzzle_id] = puzzle_data
            else:
                filtered_count += 1
        
        if filtered_count > 0:
            print(f"Filtered out {filtered_count} puzzles exceeding max grid size {self.max_gridsize}")
            print(f"Remaining puzzles: {len(filtered_data)} out of {original_count}")
        
        return filtered_data
    
    def _puzzle_meets_gridsize_requirement(self, puzzle_data: Dict[str, Any]) -> bool:
        """Check if all grids in a puzzle meet the grid size requirement."""
        for example in puzzle_data.get('train', []):
            if not self._grid_meets_size_requirement(example.get('input', [])) or \
               not self._grid_meets_size_requirement(example.get('output', [])):
                return False
        
        for example in puzzle_data.get('test', []):
            if not self._grid_meets_size_requirement(example.get('input', [])) or \
               not self._grid_meets_size_requirement(example.get('output', [])):
                return False
        
        return True
    
    def _grid_meets_size_requirement(self, grid: List[List[int]]) -> bool:
        """Check if a grid meets the size requirement."""
        if not grid:
            return True
        
        height = len(grid)
        width = len(grid[0]) if grid else 0
        
        return height <= self.max_gridsize and width <= self.max_gridsize
    
    def _get_generators(self) -> dict:
        """Get generator functions from both regular and eval modules."""
        prefix = 'generate_'
        result = {}
        
        # Load from regular generators
        result.update({
            name[len(prefix):]: getattr(generators, name) 
            for name in dir(generators) if name.startswith(prefix)
        })
        
        # Load from eval generators
        result.update({
            name[len(prefix):]: getattr(generators_eval, name) 
            for name in dir(generators_eval) if name.startswith(prefix)
        })
        
        return result
        
    def _get_verifiers(self) -> dict:
        """Get verifier functions from both regular and eval modules."""
        prefix = 'verify_'
        result = {}
        
        # Load from regular verifiers
        result.update({
            name[len(prefix):]: getattr(verifiers, name) 
            for name in dir(verifiers) if name.startswith(prefix)
        })
        
        # Load from eval verifiers
        result.update({
            name[len(prefix):]: getattr(verifiers_eval, name) 
            for name in dir(verifiers_eval) if name.startswith(prefix)
        })
        
        return result
    
    def __iter__(self):
        """Make DataLoader iterable."""
        return self
        
    def reset(self):
        """Start a new epoch by shuffling puzzle IDs."""
        self.current_epoch_puzzles = self.all_puzzle_ids.copy()
        if self.shuffle:
            random.shuffle(self.current_epoch_puzzles)
        self.current_index = 0
    
    def _update_timing(self, start_time: float, current_time: float):
        """Update timing statistics and check for warnings."""
        # Track time inside DataLoader
        end_time = time.time()
        time_inside = end_time - start_time
        time_outside = current_time - self.last_call_time if self.last_call_time is not None else 0.0
        
        self.total_time_inside += time_inside
        self.last_call_time = end_time
        self.call_count += 1
        
        # Update rolling window
        self.recent_inside_times.append(time_inside)
        self.recent_outside_times.append(time_outside)
        
        # Keep only last window_size measurements
        if len(self.recent_inside_times) > self.window_size:
            self.recent_inside_times.pop(0)
            self.recent_outside_times.pop(0)
        
        # Check and warn if DataLoader is taking too much time (every call, but using rolling average)
        self._check_timing_warning()
    
    def _check_timing_warning(self):
        """Check if DataLoader is taking too much time and warn if needed."""
        # Only warn if we have sufficient data (at least 10 calls)
        if self.call_count < 10:
            return
            
        # Calculate rolling average over recent calls
        recent_inside_total = sum(self.recent_inside_times)
        recent_outside_total = sum(self.recent_outside_times)
        recent_total_time = recent_inside_total + recent_outside_total
        
        if recent_total_time > 0:
            inside_percentage = recent_inside_total / recent_total_time
            if inside_percentage > self.warn_threshold:
                window_size = len(self.recent_inside_times)
                print(f"⚠️  WARNING: DataLoader is using {inside_percentage:.1%} of total time "
                      f"(threshold: {self.warn_threshold:.1%}, averaged over last {window_size} calls)")
                print(f"   Recent inside time: {recent_inside_total:.3f}s")
                print(f"   Recent outside time: {recent_outside_total:.3f}s")
                print(f"   Total calls: {self.call_count}")
    
    def get_timing_stats(self) -> Dict[str, Any]:
        """Get detailed timing statistics."""
        total_time = self.total_time_inside + self.total_time_outside
        if total_time == 0:
            return {"error": "No timing data available"}
            
        return {
            "total_calls": self.call_count,
            "time_inside": self.total_time_inside,
            "time_outside": self.total_time_outside,
            "total_time": total_time,
            "inside_percentage": self.total_time_inside / total_time,
            "outside_percentage": self.total_time_outside / total_time,
            "avg_time_per_call": self.total_time_inside / max(self.call_count, 1),
            "calls_per_second": self.call_count / total_time if total_time > 0 else 0
        }
        
    def __next__(self) -> List[Dict[str, Any]]:
        """Get next batch of puzzles in epoch order."""
        # Track time outside DataLoader
        current_time = time.time()
        if self.last_call_time is not None:
            self.total_time_outside += current_time - self.last_call_time
        
        start_time = current_time
        
        if not self.arc_data:
            raise StopIteration
        
        batch = []
        for _ in range(self.batch_size):
            # Check if we've reached the end of the current epoch
            if self.current_index >= len(self.current_epoch_puzzles):
                # If we have some puzzles in the batch, return them
                if batch:
                    break
                # Otherwise, prepare next epoch and stop iteration
                self.reset()
                raise StopIteration
                
            # Get the next puzzle ID in this epoch
            puzzle_id = self.current_epoch_puzzles[self.current_index]
            self.current_index += 1
            
            # Load original puzzle OR generate new one based on whether generator exists and use_generators is enabled
            if (self.use_generators and 
                puzzle_id in self.generators_mapper and 
                puzzle_id in self.verifiers_mapper):
                puzzle = self._generate_new_puzzle(puzzle_id)
            else:
                puzzle = self._load_original_puzzle(puzzle_id)
            
            # Apply augmentation after loading/generation
            if self.augment:
                puzzle = self._augment_puzzle(puzzle)
            
            batch.append(puzzle)
        
        # Track timing
        self._update_timing(start_time, current_time)
        
        # Return single puzzle if batch_size is 1 for backward compatibility
        if self.batch_size == 1:
            return batch[0]
        else:
            return batch
    
    def _load_original_puzzle(self, puzzle_id: str) -> Dict[str, Any]:
        """Load the original puzzle without any modifications."""
        arc_puzzle = self.arc_data[puzzle_id]
        
        # Get examples (train only if train_only=True, otherwise train + test)
        all_examples = arc_puzzle['train'] if self.train_only else arc_puzzle['train'] + arc_puzzle['test']
        
        # Limit examples if needed
        if len(all_examples) > self.max_examples_per_puzzle:
            if self.shuffle:
                all_examples = random.sample(all_examples, self.max_examples_per_puzzle)
            else:
                all_examples = all_examples[:self.max_examples_per_puzzle]
        
        # Split back into train/test, preserving at least 1 for each if possible
        if len(all_examples) >= 2:
            # Use at least 1 for train, rest for test
            n_train = max(1, min(len(arc_puzzle['train']), len(all_examples) - 1))
            train_examples = [ex.copy() for ex in all_examples[:n_train]]
            test_examples = [ex.copy() for ex in all_examples[n_train:]]
        elif len(all_examples) == 1:
            # Edge case: only one example, use it as train
            train_examples = [all_examples[0].copy()]
            test_examples = []
        else:
            # Edge case: no examples
            train_examples = []
            test_examples = []
        
        return {
            'task_id': puzzle_id,
            'train': train_examples,
            'test': test_examples
        }
    
    def _generate_new_puzzle(self, task_id: str) -> Dict[str, Any]:
        """Generate a new puzzle using the generator for the given task ID."""
        arc_puzzle = self.arc_data[task_id]
        
        # Get generator and verifier
        generator = self.generators_mapper[task_id]
        verifier = self.verifiers_mapper[task_id]
        
        # Generate examples matching the structure of the original, but limit to max_examples_per_puzzle
        n_train = len(arc_puzzle['train'])
        n_test = len(arc_puzzle['test'])
        total_examples_needed = min(n_train + n_test, self.max_examples_per_puzzle)
        
        examples = []
        seen = set()
        max_attempts = 1000  # Prevent infinite loops
        attempts = 0
        
        while len(examples) < total_examples_needed and attempts < max_attempts:
            attempts += 1
            try:
                example = generator(self.diff_lb, self.diff_ub)
                assert is_grid(example['input'])
                assert is_grid(example['output'])
                assert verifier(example['input']) == example['output']
                assert example['input'] != example['output']
                assert self._grid_meets_size_requirement(example['input'])
                assert self._grid_meets_size_requirement(example['output'])
                
                identifier = str(example['input'])  # Use string representation
                if identifier not in seen:
                    examples.append(example)
                    seen.add(identifier)
            except:
                continue  # Skip failed generations
        
        if len(examples) < total_examples_needed:
            # Fallback to original puzzle if generation fails
            return self._load_original_puzzle(task_id)
        
        # Split into train and test, respecting original proportions when possible
        if total_examples_needed >= 2:
            # Use at least 1 for train, rest for test, but respect original proportions
            original_train_ratio = n_train / (n_train + n_test) if (n_train + n_test) > 0 else 0.5
            n_train_limited = max(1, min(int(total_examples_needed * original_train_ratio), total_examples_needed - 1))
            train_examples = examples[:n_train_limited]
            test_examples = examples[n_train_limited:]
        elif total_examples_needed == 1:
            # Edge case: only one example, use it as train
            train_examples = examples
            test_examples = []
        else:
            # Edge case: no examples
            train_examples = []
            test_examples = []
        
        return {
            'task_id': f"{task_id}_generated",
            'train': train_examples,
            'test': test_examples
        }
    
    def _augment_puzzle(self, puzzle: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply augmentations to all examples in a puzzle consistently.
        This includes both example sampling (when augment=True) and transformations.
        """
        # First, perform example sampling augmentation
        puzzle = self._augment_example_sampling(puzzle)
        
        # Apply the same transformation to all train and test examples
        # Choose augmentation parameters once for the entire puzzle
        
        # Always apply color permutation
        color_map = self._generate_color_permutation(puzzle)
        
        # Always apply geometric transformation
        transform = self._choose_geometric_transform()
        
        # Choose scaling factor (1x, 2x, 3x, 4x, 5x, etc.) - ensure max dimension <= 30
        scale_factor = self._choose_scale_factor(puzzle)
        
        # Apply transformations to all examples
        for example in puzzle['train']:
            example['input'], example['output'] = self._apply_color_permutation_to_grids(
                example['input'], example['output'], color_map)
            example['input'], example['output'] = self._apply_geometric_transform_to_grids(
                example['input'], example['output'], transform)
            example['input'], example['output'] = self._apply_scaling_to_grids(
                example['input'], example['output'], scale_factor)
        
        for example in puzzle['test']:
            example['input'], example['output'] = self._apply_color_permutation_to_grids(
                example['input'], example['output'], color_map)
            example['input'], example['output'] = self._apply_geometric_transform_to_grids(
                example['input'], example['output'], transform)
            example['input'], example['output'] = self._apply_scaling_to_grids(
                example['input'], example['output'], scale_factor)
        
        return puzzle
    
    def _augment_example_sampling(self, puzzle: Dict[str, Any]) -> Dict[str, Any]:
        """
        Augment puzzle by randomly sampling training and test examples.
        When augment=True, randomly samples between min_examples_per_puzzle and max_examples_per_puzzle 
        training examples from all available examples, plus 1 test example.
        """
        # Get all available examples (both train and test)
        all_examples = puzzle['train'] + puzzle['test']
        
        if len(all_examples) < self.min_examples_per_puzzle + 1:
            # Not enough examples to satisfy min + 1 test, fail explicitly
            assert False, f"Puzzle {puzzle['task_id']} has {len(all_examples)} examples but needs at least {self.min_examples_per_puzzle + 1} (min_examples_per_puzzle={self.min_examples_per_puzzle} + 1 test)"
        
        # Randomly sample number of training examples between min and max
        n_train = random.randint(self.min_examples_per_puzzle, 
                                min(self.max_examples_per_puzzle, len(all_examples) - 1))
        
        # Shuffle all examples to randomize selection
        random.shuffle(all_examples)
        
        # Select n_train examples for training
        train_examples = [ex.copy() for ex in all_examples[:n_train]]
        
        # Select 1 example for testing from remaining examples
        test_examples = [all_examples[n_train].copy()]
        
        return {
            'task_id': puzzle['task_id'],
            'train': train_examples,
            'test': test_examples
        }
    
    def _generate_color_permutation(self, puzzle: Dict[str, Any]) -> Dict[int, int]:
        """Generate a consistent color permutation for the entire puzzle."""
        # Get all unique colors in the entire puzzle
        all_colors = set()
        for example in puzzle['train'] + puzzle['test']:
            for row in example['input'] + example['output']:
                all_colors.update(row)
        
        # Create a random permutation, keeping 0 (background) as 0
        colors = list(all_colors)
        if 0 in colors:
            colors.remove(0)
        
        # Shuffle non-zero colors
        shuffled = colors.copy()
        random.shuffle(shuffled)
        
        # Create mapping
        color_map = {0: 0}  # Background stays the same
        for old, new in zip(colors, shuffled):
            color_map[old] = new
            
        return color_map
    
    def _choose_geometric_transform(self) -> str:
        """Choose a random geometric transformation."""
        transforms = ['rot90', 'rot180', 'rot270', 'flip_h', 'flip_v', 'transpose']
        return random.choice(transforms)
    
    def _choose_scale_factor(self, puzzle: Dict[str, Any]) -> int:
        """Choose a scaling factor ensuring max dimension <= 30."""
        # Find maximum dimension in the puzzle
        max_dim = 0
        for example in puzzle['train'] + puzzle['test']:
            for grid in [example['input'], example['output']]:
                height = len(grid)
                width = len(grid[0]) if grid else 0
                max_dim = max(max_dim, height, width)
        
        # Choose maximum safe scaling factor based on current max dimension
        if max_dim == 0:
            max_scale = 1
        else:
            max_scale = 30 // max_dim
        
        # Ensure at least 1x scaling
        max_scale = max(1, max_scale)
        
        # Randomly choose scale factor from 1 to max_scale
        return random.randint(1, max_scale)
    
    def _apply_color_permutation_to_grids(self, input_grid: List[List[int]], output_grid: List[List[int]], color_map: Dict[int, int]):
        """Apply color permutation to both input and output grids."""
        input_grid = [[color_map.get(cell, cell) for cell in row] for row in input_grid]
        output_grid = [[color_map.get(cell, cell) for cell in row] for row in output_grid]
        return input_grid, output_grid
    
    def _apply_geometric_transform_to_grids(self, input_grid: List[List[int]], output_grid: List[List[int]], transform: str):
        """Apply geometric transformation to both input and output grids."""
        input_grid = self._transform_grid(input_grid, transform)
        output_grid = self._transform_grid(output_grid, transform)
        return input_grid, output_grid
    
    def _apply_scaling_to_grids(self, input_grid: List[List[int]], output_grid: List[List[int]], scale_factor: int):
        """Apply scaling to both input and output grids."""
        input_grid = self._scale_grid(input_grid, scale_factor)
        output_grid = self._scale_grid(output_grid, scale_factor)
        return input_grid, output_grid
        
    def _transform_grid(self, grid: List[List[int]], transform: str) -> List[List[int]]:
        """Apply a specific transformation to a grid."""
        if transform == 'rot90':
            return [list(row) for row in zip(*grid[::-1])]
        elif transform == 'rot180':
            return [row[::-1] for row in grid[::-1]]
        elif transform == 'rot270':
            return [list(row) for row in zip(*grid)][::-1]
        elif transform == 'flip_h':
            return [row[::-1] for row in grid]
        elif transform == 'flip_v':
            return grid[::-1]
        elif transform == 'transpose':
            return [list(row) for row in zip(*grid)]
        else:
            return grid
    
    def _scale_grid(self, grid: List[List[int]], scale_factor: int) -> List[List[int]]:
        """Scale up a grid by the given factor."""
        if scale_factor == 1:
            return grid
            
        scaled_grid = []
        for row in grid:
            # Scale each row horizontally
            scaled_row = []
            for cell in row:
                scaled_row.extend([cell] * scale_factor)
            
            # Duplicate the scaled row vertically
            for _ in range(scale_factor):
                scaled_grid.append(scaled_row.copy())
        
        return scaled_grid
    
    @classmethod
    def get_dataset_names(cls) -> Dict[str, List[str]]:
        """
        Get all available dataset names.
        
        Returns:
            Dictionary containing 'core' and 'additional' dataset lists
        """
        core_datasets = ["ARC-1 train", "ARC-1 eval", "ARC-2 train", "ARC-2 eval"]
        
        additional_datasets = [
            "1D-ARC", "arc_1d", "ARC_synthetic_extend", "arc-community", 
            "arc-dataset-diva", "arc-dataset-tama", "ARC-Heavy", "ConceptARC", 
            "dbigham", "IPARC", "Mini-ARC", "nosound", "PQA", 
            "Sequence_ARC", "Sort-of-ARC", "synth_riddles"
        ]
        
        return {
            "core": core_datasets,
            "additional": additional_datasets
        }

