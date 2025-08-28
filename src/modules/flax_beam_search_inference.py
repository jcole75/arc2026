#!/usr/bin/env python3
"""
flax_beam_search_inference.py - Beam search inference for TTRL incorrect answer generation

This module provides beam search inference specifically for generating incorrect answers
for Test-Time Reinforcement Learning (TTRL). It runs inference on training dataset samples
and returns both correct and incorrect answers for DPO training.
"""

import math
import os
import pandas as pd
import numpy as np
import logging
from typing import List, Tuple, Dict, Optional

# Set environment variables BEFORE importing JAX
os.environ['JAX_PLATFORMS'] = ''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import jax
import jax.numpy as jnp
from flax import jax_utils
from flax.training.common_utils import shard
from datasets import Dataset
from tqdm import tqdm
from transformers import FlaxAutoModelForSeq2SeqLM, AutoConfig, AutoTokenizer

try:
    from .flax_cfpr_wrapper import FlaxCFPRIterativeT5
except ImportError:
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    try:
        from flax_cfpr_wrapper import FlaxCFPRIterativeT5
    except ImportError:
        FlaxCFPRIterativeT5 = None

logger = logging.getLogger(__name__)


def calculate_rowwise_char_difference(grid1: List[List[int]], grid2: List[List[int]]) -> float:
    """
    Calculate the row-wise character difference between two grids.
    
    Args:
        grid1: First grid (typically predicted answer)
        grid2: Second grid (typically correct answer)
        
    Returns:
        Difference score (0.0 = identical, 1.0 = completely different)
    """
    if not grid1 or not grid2:
        return 1.0  # Maximum difference for empty grids
    
    # Convert grids to same dimensions for comparison
    max_rows = max(len(grid1), len(grid2))
    max_cols = max(len(grid1[0]) if grid1 else 0, len(grid2[0]) if grid2 else 0)
    
    if max_rows == 0 or max_cols == 0:
        return 1.0
    
    # Pad grids to same size for comparison
    def pad_grid(grid, target_rows, target_cols):
        padded = []
        for i in range(target_rows):
            if i < len(grid):
                row = grid[i][:target_cols]  # Truncate if too long
                row.extend([0] * (target_cols - len(row)))  # Pad if too short
                padded.append(row)
            else:
                padded.append([0] * target_cols)  # Add empty rows
        return padded
    
    padded_grid1 = pad_grid(grid1, max_rows, max_cols)
    padded_grid2 = pad_grid(grid2, max_rows, max_cols)
    
    # Calculate row-wise differences
    total_cells = 0
    different_cells = 0
    
    for i in range(max_rows):
        for j in range(max_cols):
            total_cells += 1
            if padded_grid1[i][j] != padded_grid2[i][j]:
                different_cells += 1
    
    return different_cells / total_cells if total_cells > 0 else 1.0


def calculate_rowwise_char_difference_from_strings(str1: str, str2: str) -> float:
    """
    Calculate row-wise character-level difference between two grid strings.
    This is the preferred method for comparing string outputs directly.
    
    Args:
        str1: First grid string (space-separated format)
        str2: Second grid string (space-separated format)
        
    Returns:
        Difference ratio (0.0 = identical, 1.0 = completely different)
    """
    if not str1 or not str2:
        return 1.0
    
    # Split by spaces to get rows
    rows1 = str1.strip().split()
    rows2 = str2.strip().split()
    
    # If different number of rows, they're completely different
    if len(rows1) != len(rows2):
        return 1.0
    
    total_chars = 0
    different_chars = 0
    
    # Compare character by character within each row
    for row1, row2 in zip(rows1, rows2):
        # If rows have different lengths, count all chars as different
        max_len = max(len(row1), len(row2))
        total_chars += max_len
        
        for i in range(max_len):
            char1 = row1[i] if i < len(row1) else ''
            char2 = row2[i] if i < len(row2) else ''
            if char1 != char2:
                different_chars += 1
    
    return different_chars / total_chars if total_chars > 0 else 0.0


def calculate_wordwise_difference(grid1: List[List[int]], grid2: List[List[int]]) -> float:
    """
    Calculate the word-wise difference between two grids (treats each cell value as a "word").
    
    Args:
        grid1: First grid (typically predicted answer)
        grid2: Second grid (typically correct answer)
        
    Returns:
        Difference score (0.0 = identical, 1.0 = completely different)
    """
    # For now, this is the same as rowwise_char since each cell is already a discrete value
    # Could be extended to consider patterns or higher-level features
    return calculate_rowwise_char_difference(grid1, grid2)


def parse_grid_from_string(grid_str: str) -> List[List[int]]:
    """
    Parse grid from various string formats.
    
    Args:
        grid_str: String representation of grid
        
    Returns:
        Grid as list of lists of integers
    """
    grid_str = grid_str.strip()
    
    # Try standard Python list format first
    try:
        result = eval(grid_str)
        # Validate it's a proper grid
        if isinstance(result, list) and all(isinstance(row, list) for row in result):
            if all(isinstance(cell, int) for row in result for cell in row):
                return result
    except:
        pass
    
    # Try simple grid format (space-separated rows like "000 010 000")
    try:
        rows_str = grid_str.strip().split(' ')
        if len(rows_str) > 1:  # Multiple space-separated items
            grid = []
            for row_str in rows_str:
                if row_str.strip():  # Skip empty strings
                    # Convert each character to int
                    row = [int(c) for c in row_str.strip()]
                    grid.append(row)
            
            if grid and all(len(row) == len(grid[0]) for row in grid):  # Rectangular
                return grid
    except (ValueError, TypeError):
        pass
        
    # Try prefixed grid format (with dimensions like "239 15 15 795243 777777797777777...")
    try:
        parts = grid_str.strip().split()
        if len(parts) >= 4:
            # Try to parse as: task_id height width checksum grid_data...
            try:
                height = int(parts[1])
                width = int(parts[2])
                
                # Skip task_id, height, width, checksum (first 4 parts)
                grid_data_parts = parts[4:]
                
                if len(grid_data_parts) >= height:
                    grid = []
                    for i in range(height):
                        row_str = grid_data_parts[i]
                        if len(row_str) == width:
                            row = [int(c) for c in row_str]
                            grid.append(row)
                        else:
                            raise ValueError(f"Row length mismatch")
                    return grid
            except (ValueError, IndexError):
                pass
                
        # Try flattened format with dimensions
        if len(parts) >= 3:
            try:
                height = int(parts[-2])  # Second to last might be height
                width = int(parts[-1])   # Last might be width
                
                # Find the grid data (should be one long string)
                for part in parts[:-2]:
                    if len(part) == height * width:
                        grid = []
                        for i in range(height):
                            row = [int(part[i * width + j]) for j in range(width)]
                            grid.append(row)
                        return grid
            except (ValueError, IndexError):
                pass
    except Exception:
        pass
    
    # If all parsing attempts fail, raise error
    raise ValueError(f"Could not parse grid from string: {grid_str[:100]}...")


def select_candidates_by_strategy(
    candidates: List[Tuple[List[List[int]], str]], 
    correct_answer: List[List[int]], 
    strategy: str, 
    diff_method: str, 
    samples_per_task: int
) -> List[Tuple[List[List[int]], str]]:
    """
    Select candidates based on the specified strategy and difference method.
    
    Args:
        candidates: List of (grid, prediction_text) tuples
        correct_answer: The correct answer grid
        strategy: Selection strategy ('max_diff', 'min_diff', 'min_max_diff')
        diff_method: Difference calculation method ('rowwise_char', 'wordwise')
        samples_per_task: Number of samples to select per task
        
    Returns:
        Selected candidates
    """
    if not candidates or samples_per_task <= 0:
        return []
    
    # Calculate differences for all candidates
    diff_func = calculate_rowwise_char_difference if diff_method == 'rowwise_char' else calculate_wordwise_difference
    
    candidate_diffs = []
    for grid, text in candidates:
        # Skip candidates that are identical to correct answer
        if grid == correct_answer:
            continue
        diff = diff_func(grid, correct_answer)
        candidate_diffs.append((grid, text, diff))
    
    if not candidate_diffs:
        return []  # No incorrect candidates found
    
    # Sort by difference score
    candidate_diffs.sort(key=lambda x: x[2])  # Sort by diff score (ascending)
    
    # Select based on strategy
    selected = []
    
    if strategy == 'min_diff':
        # Select most similar (lowest diff scores)
        selected = candidate_diffs[:samples_per_task]
    elif strategy == 'max_diff':
        # Select most different (highest diff scores)
        selected = candidate_diffs[-samples_per_task:]
    elif strategy == 'min_max_diff':
        # Select both most similar and most different
        if samples_per_task == 1:
            # If only 1 sample, choose most different
            selected = candidate_diffs[-1:]
        else:
            # Split between most similar and most different
            half = samples_per_task // 2
            remainder = samples_per_task % 2
            
            # Take most similar
            min_candidates = candidate_diffs[:half + remainder]
            # Take most different  
            max_candidates = candidate_diffs[-half:]
            
            selected = min_candidates + max_candidates
    else:
        # Default to max_diff if strategy not recognized
        selected = candidate_diffs[-samples_per_task:]
    
    # Return only grid and text (remove diff score)
    return [(grid, text) for grid, text, diff in selected]


def sample_tasks_for_per_task_strategy(df: pd.DataFrame, samples_per_task: int) -> pd.DataFrame:
    """
    Sample dataset to get a specific number of samples per unique task for beam search.
    
    Args:
        df: Original dataset DataFrame
        samples_per_task: Number of samples to keep per task
        
    Returns:
        Sampled DataFrame with at most samples_per_task samples per unique task
    """
    if 'task_id' not in df.columns:
        logger.warning("No 'task_id' column found for per-task sampling, using first N samples")
        return df.head(samples_per_task * 10)  # Fallback: assume ~10 tasks
    
    # Group by task_id and sample
    sampled_dfs = []
    unique_tasks = df['task_id'].unique()
    
    for task_id in unique_tasks:
        task_df = df[df['task_id'] == task_id]
        # Take first samples_per_task samples for this task (you could randomize this)
        sampled_task_df = task_df.head(samples_per_task)
        sampled_dfs.append(sampled_task_df)
    
    # Combine all sampled tasks
    result_df = pd.concat(sampled_dfs, ignore_index=True)
    
    logger.info(f"Per-task sampling: {len(unique_tasks)} unique tasks")
    logger.info(f"Sampled {samples_per_task} samples per task = {len(result_df)} total samples for beam search")
    
    return result_df


def data_loader(rng, dataset, batch_size):
    """A simple data loader for pre-formatted dataset."""
    steps_per_epoch = math.ceil(len(dataset) / batch_size)
    indices = np.arange(len(dataset))
    
    for i in range(steps_per_epoch):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        batch_indices = indices[start_idx:end_idx]
        yield dataset[batch_indices]


def generate_beam_search_candidates(
    model,
    tokenizer,
    dataset_file: str,
    batch_size: int = 4,
    num_beams: int = 8,
    num_return_sequences: int = 6,
    temperature: float = 1.2,
    max_input_length: int = 3000,
    max_output_length: int = 600,
    diversity_penalty: float = 1.0,
    num_beam_groups: int = 2,
    samples_per_task: Optional[int] = None
) -> pd.DataFrame:
    """
    Generate beam search candidates for TTRL training.
    
    Args:
        model: Flax model for inference
        tokenizer: Tokenizer for encoding/decoding
        dataset_file: Path to training dataset CSV file
        batch_size: Batch size for inference
        num_beams: Number of beams for beam search
        num_return_sequences: Number of sequences to return per input
        temperature: Sampling temperature
        max_input_length: Maximum input sequence length
        max_output_length: Maximum output sequence length
        diversity_penalty: Diversity penalty for diverse beam search
        num_beam_groups: Number of beam groups for diverse beam search
        samples_per_task: Number of samples per task (for per-task sampling strategy)
        
    Returns:
        DataFrame with original data plus generated candidates
    """
    
    def preprocess_function(examples):
        return tokenizer(
            examples["prompt"],
            max_length=max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="np"
        )

    # Load and prepare dataset
    original_df = pd.read_csv(dataset_file)
    total_samples = len(original_df)
    logger.info(f"Loaded full dataset with {total_samples} samples")
    
    # Debug: Check dataset structure
    logger.info(f"Dataset columns: {list(original_df.columns)}")
    if len(original_df) > 0:
        logger.info(f"Sample correct_answer: {str(original_df['correct_answer'].iloc[0])[:100]}...")
        # Check for NaN values
        nan_count = original_df['correct_answer'].isna().sum()
        if nan_count > 0:
            logger.warning(f"Found {nan_count} NaN values in correct_answer column!")
    
    # Apply sampling strategy
    if samples_per_task is not None:
        # Use per-task sampling strategy
        original_df = sample_tasks_for_per_task_strategy(original_df, samples_per_task)
        logger.info(f"Applied per-task sampling for beam search candidate generation")
    else:
        logger.info(f"Using full dataset with {total_samples} samples for beam search candidate generation")
    
    dataset = Dataset.from_pandas(original_df)
    
    encoded_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=[col for col in dataset.column_names if col not in ['input_ids', 'attention_mask']]
    )
    encoded_dataset.set_format(type="numpy", columns=["input_ids", "attention_mask"])

    # Prepare model parameters
    replicated_params = jax_utils.replicate(model.params)
    
    # Configure generation parameters for diverse beam search
    gen_kwargs = {
        "max_length": max_output_length,
        "num_beams": num_beams,
        "num_return_sequences": num_return_sequences,
        "num_beam_groups": num_beam_groups,
        "diversity_penalty": diversity_penalty,
        "do_sample": False,  # Use beam search, not sampling
        "early_stopping": True,
        "temperature": temperature if num_beams == 1 else 1.0,  # Only use temperature for sampling
    }
    
    logger.info(f"Beam search config: beams={num_beams}, groups={num_beam_groups}, "
               f"sequences={num_return_sequences}, diversity_penalty={diversity_penalty}")

    def generate_step(params, batch):
        return model.generate(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            **gen_kwargs
        ).sequences

    p_generate_step = jax.pmap(generate_step, "batch")

    num_devices = jax.local_device_count()
    total_batch_size = batch_size * num_devices
    
    pred_loader = data_loader(jax.random.PRNGKey(42), encoded_dataset, total_batch_size)
    
    all_predictions = []
    pbar_total = math.ceil(len(encoded_dataset) / total_batch_size)
    pbar = tqdm(total=pbar_total, desc='Generating beam search candidates')

    for batch in pred_loader:
        batch_size_unpadded = batch["input_ids"].shape[0]
        pad_len = -batch_size_unpadded % num_devices
        
        if pad_len > 0:
            padded_batch = jax.tree_map(
                lambda x: np.pad(x, ((0, pad_len), (0, 0)), 
                               mode='constant', 
                               constant_values=tokenizer.pad_token_id if x.dtype==np.int32 else 0),
                batch
            )
        else:
            padded_batch = batch

        # Generate predictions
        pred_ids = p_generate_step(replicated_params, shard(padded_batch))
        
        # Reshape and remove padding
        decoded_ids = pred_ids.reshape(-1, *pred_ids.shape[2:])
        if pad_len > 0:
            decoded_ids = decoded_ids[:-pad_len]
        
        # Decode to text
        decoded_texts = tokenizer.batch_decode(decoded_ids, skip_special_tokens=True)
        
        # Group predictions by input sample
        for i in range(0, len(decoded_texts), num_return_sequences):
            all_predictions.append(decoded_texts[i : i + num_return_sequences])
            
        pbar.update(1)
    pbar.close()

    # Create results DataFrame
    pred_cols = [f"candidate_{i+1}" for i in range(num_return_sequences)]
    predictions_df = pd.DataFrame(all_predictions, columns=pred_cols)
    
    # Combine with original data
    final_df = pd.concat([original_df.iloc[:len(predictions_df)], predictions_df], axis=1)
    
    logger.info(f"Generated {len(final_df)} samples with {num_return_sequences} candidates each")
    return final_df


def filter_incorrect_candidates(
    df_with_candidates: pd.DataFrame,
    correct_answer_col: str = "correct_answer",
    candidate_cols: Optional[List[str]] = None,
    samples_per_task: Optional[int] = None,
    selection_strategy: str = "max_diff",
    diff_method: str = "rowwise_char",
    exclude_when_first_correct: bool = True
) -> pd.DataFrame:
    """
    Filter and prepare incorrect candidates for DPO training.
    
    Args:
        df_with_candidates: DataFrame with original data and candidate columns
        correct_answer_col: Name of column containing correct answers
        candidate_cols: List of candidate column names (auto-detected if None)
        samples_per_task: Number of samples to select per task (None = use all incorrect)
        selection_strategy: Strategy for selecting candidates ('max_diff', 'min_diff', 'min_max_diff')
        diff_method: Method for calculating difference ('rowwise_char', 'wordwise')
        exclude_when_first_correct: Skip items where first candidate is correct (to avoid reinforcing already correct preferences)
        
    Returns:
        DataFrame with correct/incorrect pairs for DPO training
    """
    if candidate_cols is None:
        candidate_cols = [col for col in df_with_candidates.columns if col.startswith('candidate_')]
    
    dpo_pairs = []
    excluded_first_correct = 0
    
    for idx, row in df_with_candidates.iterrows():
        correct_answer_raw = row[correct_answer_col]
        prompt = row['prompt']
        
        # Check for NaN values first
        if pd.isna(correct_answer_raw):
            logger.warning(f"Skipping task {idx}: correct_answer is NaN")
            continue
            
        correct_answer_str = str(correct_answer_raw).strip()
        
        # Check for empty or invalid strings
        if not correct_answer_str or correct_answer_str == 'nan':
            logger.warning(f"Skipping task {idx}: correct_answer is empty or nan string")
            continue
        
        # Check if first candidate is correct and exclude if configured
        if exclude_when_first_correct and candidate_cols:
            first_candidate_col = candidate_cols[0]  # Usually 'candidate_1'
            if first_candidate_col in row:
                first_candidate_str = str(row[first_candidate_col]).strip()
                if first_candidate_str == correct_answer_str:
                    excluded_first_correct += 1
                    continue  # Skip this entire row - no need for reinforcement when first generation is already correct
        
        # For DPO training, we work with strings directly - no need to parse grids
        # This avoids parsing errors and is more efficient
        
        # Collect candidate strings that are different from correct answer
        candidates = []
        for col in candidate_cols:
            candidate_str = str(row[col]).strip()
            if candidate_str and candidate_str != correct_answer_str:  # Non-empty and different from correct
                candidates.append(candidate_str)
        
        if not candidates:
            continue  # No valid incorrect candidates for this task
        
        # Apply intelligent selection if configured
        if samples_per_task is not None and samples_per_task > 0:
            # Calculate differences using string-based comparison
            candidate_diffs = []
            for candidate in candidates:
                if diff_method == 'rowwise_char':
                    diff = calculate_rowwise_char_difference_from_strings(correct_answer_str, candidate)
                else:
                    # For wordwise, treat as simple string difference
                    diff = 1.0 if candidate != correct_answer_str else 0.0
                candidate_diffs.append((diff, candidate))
            
            # Select based on strategy
            if selection_strategy == 'max_diff':
                # Select most different candidates
                candidate_diffs.sort(key=lambda x: x[0], reverse=True)
                selected_candidates = [cand for _, cand in candidate_diffs[:samples_per_task]]
            elif selection_strategy == 'min_diff':
                # Select most similar candidates
                candidate_diffs.sort(key=lambda x: x[0])
                selected_candidates = [cand for _, cand in candidate_diffs[:samples_per_task]]
            elif selection_strategy == 'min_max_diff':
                # Select both most similar and most different
                candidate_diffs.sort(key=lambda x: x[0])
                half_samples = samples_per_task // 2
                selected_candidates = [cand for _, cand in candidate_diffs[:half_samples]]  # Most similar
                if samples_per_task > half_samples:
                    selected_candidates.extend([cand for _, cand in candidate_diffs[-samples_per_task+half_samples:]])  # Most different
            else:
                # Fallback: just take first N
                selected_candidates = candidates[:samples_per_task]
        else:
            # Use all incorrect candidates (original behavior)
            selected_candidates = candidates
        
        # Create DPO training pairs from selected candidates
        for candidate_str in selected_candidates:
            dpo_pairs.append({
                'prompt': prompt,
                'correct_answer': correct_answer_str,
                'incorrect_answer': candidate_str,
                'original_task_id': row.get('task_id', idx)
            })
    
    dpo_df = pd.DataFrame(dpo_pairs)
    logger.info(f"Created {len(dpo_df)} DPO training pairs from {len(df_with_candidates)} original samples")
    if exclude_when_first_correct and excluded_first_correct > 0:
        logger.info(f"Excluded {excluded_first_correct} items where first candidate was already correct (no reinforcement needed)")
    
    # Validate and log statistics
    if len(dpo_df) > 0:
        # Check for identical correct/incorrect pairs (should be 0)
        identical_pairs = (dpo_df['correct_answer'] == dpo_df['incorrect_answer']).sum()
        if identical_pairs > 0:
            logger.warning(f"Found {identical_pairs} DPO pairs where correct and incorrect answers are identical!")
            # Remove these bad pairs
            dpo_df = dpo_df[dpo_df['correct_answer'] != dpo_df['incorrect_answer']]
            logger.info(f"Removed identical pairs, remaining: {len(dpo_df)} DPO pairs")
        
        # Log task distribution statistics
        unique_tasks = len(dpo_df['original_task_id'].unique())
        avg_pairs_per_task = len(dpo_df) / unique_tasks if unique_tasks > 0 else 0
        logger.info(f"DPO pairs distribution: {unique_tasks} tasks, avg {avg_pairs_per_task:.2f} pairs per task")
        
        # Check for duplicate pairs (same prompt + correct + incorrect)
        duplicate_pairs = dpo_df.duplicated(subset=['prompt', 'correct_answer', 'incorrect_answer']).sum()
        if duplicate_pairs > 0:
            logger.warning(f"Found {duplicate_pairs} duplicate DPO pairs, removing...")
            dpo_df = dpo_df.drop_duplicates(subset=['prompt', 'correct_answer', 'incorrect_answer'])
            logger.info(f"After deduplication: {len(dpo_df)} DPO pairs")
    
    return dpo_df


def run_beam_search_for_ttrl(
    model,
    tokenizer,
    dataset_file: str,
    output_file: str,
    batch_size: int = 4,
    num_beams: int = 8,
    num_return_sequences: int = 6,
    diversity_penalty: float = 1.0,
    num_beam_groups: int = 2,
    max_input_length: int = 3000,
    max_output_length: int = 600,
    temperature: float = 1.2,
    samples_per_task: Optional[int] = None,
    selection_strategy: str = "max_diff",
    diff_method: str = "rowwise_char",
    exclude_when_first_correct: bool = True
) -> str:
    """
    Complete pipeline for generating TTRL training data via beam search.
    
    Args:
        model: Loaded Flax model
        tokenizer: Loaded tokenizer
        dataset_file: Path to input training dataset
        output_file: Path to save DPO training data
        batch_size: Inference batch size
        num_beams: Number of beams for search
        num_return_sequences: Number of candidates to return per input
        diversity_penalty: Penalty for diverse beam search
        num_beam_groups: Number of beam groups
        max_input_length: Max input tokens
        max_output_length: Max output tokens  
        temperature: Generation temperature
        samples_per_task: Number of samples to select per task (None = use all incorrect)
        selection_strategy: Strategy for selecting candidates ('max_diff', 'min_diff', 'min_max_diff')
        diff_method: Method for calculating difference ('rowwise_char', 'wordwise')
        
    Returns:
        Path to generated DPO training file
    """
    logger.info("Starting beam search candidate generation for TTRL")
    
    # Generate candidates
    candidates_df = generate_beam_search_candidates(
        model=model,
        tokenizer=tokenizer,
        dataset_file=dataset_file,
        batch_size=batch_size,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        temperature=temperature,
        max_input_length=max_input_length,
        max_output_length=max_output_length,
        diversity_penalty=diversity_penalty,
        num_beam_groups=num_beam_groups,
        samples_per_task=samples_per_task
    )
    
    # Filter to create DPO pairs
    dpo_df = filter_incorrect_candidates(
        candidates_df,
        samples_per_task=samples_per_task,
        selection_strategy=selection_strategy,
        diff_method=diff_method,
        exclude_when_first_correct=exclude_when_first_correct
    )
    
    # Save results
    dpo_df.to_csv(output_file, index=False)
    logger.info(f"Saved {len(dpo_df)} DPO training pairs to {output_file}")
    
    # Generate HTML inspection report automatically
    try:
        import os
        import sys
        # Import the inspection function
        current_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sys.path.insert(0, current_dir)
        from generate_ttrl_inspection import create_ttrl_inspection_report
        
        # Create HTML report path
        html_output = output_file.replace('.csv', '_inspection.html')
        
        # Extract model name from output file path
        filename = os.path.basename(output_file)
        model_name = filename.replace('ttrl_dpo_', '').replace('.csv', '').replace('_', '-')
        
        # Generate the inspection report
        create_ttrl_inspection_report(dpo_df, html_output, model_name)
        logger.info(f"📊 Visual inspection report: {html_output}")
        
    except Exception as e:
        logger.warning(f"Failed to generate HTML inspection report: {e}")
        # Don't fail the whole process if report generation fails
    
    return output_file


def main():
    """CLI entry point for standalone beam search candidate generation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate beam search candidates for TTRL')
    parser.add_argument('--model_path', required=True, help='Path to trained model')
    parser.add_argument('--input_file', required=True, help='Input training dataset CSV')
    parser.add_argument('--output_file', required=True, help='Output DPO training data CSV')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size per device')
    parser.add_argument('--num_beams', type=int, default=8, help='Number of beams')
    parser.add_argument('--num_return_sequences', type=int, default=6, help='Candidates per input')
    parser.add_argument('--diversity_penalty', type=float, default=1.0, help='Diversity penalty')
    parser.add_argument('--num_beam_groups', type=int, default=2, help='Beam groups')
    parser.add_argument('--dtype', type=str, default='float32', help='Model dtype')
    parser.add_argument('--cfpr_params_dir', type=str, help='CFPR parameters directory')
    parser.add_argument('--temperature', type=float, default=1.2, help='Generation temperature')
    parser.add_argument('--max_input_length', type=int, default=3000, help='Max input length')
    parser.add_argument('--max_output_length', type=int, default=600, help='Max output length')
    parser.add_argument('--use_diverse_beam_search', action='store_true', help='Use diverse beam search')
    parser.add_argument('--samples_per_task', type=int, help='Number of samples per task for intelligent selection')
    parser.add_argument('--selection_strategy', type=str, default='max_diff', 
                       choices=['max_diff', 'min_diff', 'min_max_diff'], 
                       help='Strategy for selecting candidates')
    parser.add_argument('--diff_method', type=str, default='rowwise_char', 
                       choices=['rowwise_char', 'wordwise'], 
                       help='Method for calculating difference')
    parser.add_argument('--exclude_when_first_correct', action='store_true', default=False,
                       help='Exclude items where first candidate is already correct (avoids reinforcing already correct preferences)')
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    logger.info(f"JAX devices: {jax.devices()}")
    
    # Load model
    cfpr_config_path = os.path.join(args.model_path, "cfpr_config.json")
    use_cfpr = os.path.exists(cfpr_config_path) and FlaxCFPRIterativeT5 is not None
    
    if use_cfpr:
        import json
        with open(cfpr_config_path, 'r') as f:
            cfpr_config = json.load(f)
        
        logger.info(f"Loading CFPR model for beam search inference")
        model = FlaxCFPRIterativeT5.from_pretrained(
            args.model_path,
            cfpr_config,
            config_path=None,
            cfpr_params_dir=args.cfpr_params_dir,
            seed=42,
            dtype=getattr(jnp, args.dtype),
            from_pt=False
        )
    else:
        logger.info("Loading standard T5 model for beam search")
        model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
            args.model_path, 
            dtype=getattr(jnp, args.dtype)
        )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    # Generate candidates using diverse beam search if enabled
    candidates_df = generate_beam_search_candidates(
        model=model,
        tokenizer=tokenizer,
        dataset_file=args.input_file,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        num_return_sequences=args.num_return_sequences,
        temperature=args.temperature,
        max_input_length=args.max_input_length,
        max_output_length=args.max_output_length,
        diversity_penalty=args.diversity_penalty if args.use_diverse_beam_search else 0.0,
        num_beam_groups=args.num_beam_groups if args.use_diverse_beam_search else 1,
        samples_per_task=args.samples_per_task
    )
    
    # Filter to create DPO pairs
    dpo_df = filter_incorrect_candidates(
        candidates_df,
        samples_per_task=args.samples_per_task,
        selection_strategy=args.selection_strategy,
        diff_method=args.diff_method,
        exclude_when_first_correct=args.exclude_when_first_correct
    )
    
    # Save results
    dpo_df.to_csv(args.output_file, index=False)
    logger.info(f"Saved {len(dpo_df)} DPO training pairs to {args.output_file}")
    
    # Generate HTML inspection report automatically
    try:
        import sys
        # Import the inspection function
        current_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        sys.path.insert(0, current_dir)
        from generate_ttrl_inspection import create_ttrl_inspection_report
        
        # Create HTML report path
        html_output = args.output_file.replace('.csv', '_inspection.html')
        
        # Extract model name from output file path
        filename = os.path.basename(args.output_file)
        model_name = filename.replace('ttrl_dpo_', '').replace('.csv', '').replace('_', '-')
        
        # Generate the inspection report
        create_ttrl_inspection_report(dpo_df, html_output, model_name)
        logger.info(f"📊 Visual inspection report: {html_output}")
        
    except Exception as e:
        logger.warning(f"Failed to generate HTML inspection report: {e}")
        # Don't fail the whole process if report generation fails
    
    output_path = args.output_file
    
    logger.info(f"Beam search for TTRL complete. Output saved to: {output_path}")


if __name__ == "__main__":
    main()