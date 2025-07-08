"""
Flax Pod Trainer - With Hydra configuration
"""
import logging
import math
import os
import re
import time
from dataclasses import dataclass # Keep this if used elsewhere, but TrainingArguments is not used here
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Generator, Union

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from datasets import Dataset
from flax import jax_utils, traverse_util
from flax.core import unfreeze
from flax.training import train_state
from flax.training.common_utils import onehot, shard, shard_prng_key
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoTokenizer,
    FlaxAutoModelForSeq2SeqLM,
)

os.environ['JAX_PLATFORMS'] = ''
logger = logging.getLogger(__name__)


# ++ ADDED: Layer Dropout helper functions
def _resolve_layer_indices(total_layers: int, exclude_list: List[int]) -> set:
    """Resolves a list of layer indices, including negative ones."""
    resolved_indices = set()
    if not exclude_list:
        return resolved_indices
    for i in exclude_list:
        resolved_indices.add(i if i >= 0 else total_layers + i)
    return resolved_indices

def _apply_layer_dropout_to_params(params: Any, config: DictConfig, dropout_rng: jax.random.PRNGKey) -> Dict:
    """
    Applies layer dropout to a parameter tree by zeroing out parameters
    of randomly selected layers. This is a training-time-only operation.
    """
    p_unfrozen = unfreeze(params)
    layer_dropout_rate = config.get('layer_dropout_rate', 0.0)
    exclude_layers_list = config.get('layer_dropout_exclude_layers', [])
    
    # Split RNG for encoder and decoder to ensure they get different random numbers
    encoder_rng, decoder_rng = jax.random.split(dropout_rng)

    # --- Encoder Dropout ---
    if 'encoder' in p_unfrozen and 'block' in p_unfrozen['encoder']:
        encoder_layers = p_unfrozen['encoder']['block']
        num_encoder_layers = len(encoder_layers)
        encoder_exclude = _resolve_layer_indices(num_encoder_layers, exclude_layers_list)
        
        encoder_layer_rngs = jax.random.split(encoder_rng, num_encoder_layers)
        
        for i in range(num_encoder_layers):
            if i not in encoder_exclude:
                layer_params = encoder_layers[str(i)]
                should_drop = jax.random.uniform(encoder_layer_rngs[i]) < layer_dropout_rate
                
                # Use jax.lax.cond to conditionally zero out the layer's parameters
                encoder_layers[str(i)] = jax.lax.cond(
                    should_drop,
                    lambda lp: jax.tree_map(jnp.zeros_like, lp),  # Drop: return zeros
                    lambda lp: lp,                               # Keep: return original params
                    layer_params
                )

    # --- Decoder Dropout ---
    if 'decoder' in p_unfrozen and 'block' in p_unfrozen['decoder']:
        decoder_layers = p_unfrozen['decoder']['block']
        num_decoder_layers = len(decoder_layers)
        decoder_exclude = _resolve_layer_indices(num_decoder_layers, exclude_layers_list)
        
        decoder_layer_rngs = jax.random.split(decoder_rng, num_decoder_layers)

        for i in range(num_decoder_layers):
            if i not in decoder_exclude:
                layer_params = decoder_layers[str(i)]
                should_drop = jax.random.uniform(decoder_layer_rngs[i]) < layer_dropout_rate
                decoder_layers[str(i)] = jax.lax.cond(
                    should_drop,
                    lambda lp: jax.tree_map(jnp.zeros_like, lp),  # Drop: return zeros
                    lambda lp: lp,                               # Keep: return original params
                    layer_params
                )
    
    return p_unfrozen


class TrainState(train_state.TrainState):
    dropout_rng: jnp.ndarray
    
    def replicate(self):
        return jax_utils.replicate(self).replace(
            dropout_rng=shard_prng_key(self.dropout_rng)
        )

class DataProcessor:
    def __init__(self, tokenizer: AutoTokenizer, config: DictConfig):
        self.tokenizer = tokenizer
        self.config = config

    @staticmethod
    def _is_grid(grid: Any) -> bool:
        if not isinstance(grid, list) or not grid:
            return False
        if not all(isinstance(row, list) for row in grid):
            return False
        if not grid[0]:
            return all(not row for row in grid)
        first_row_len = len(grid[0])
        if not all(len(row) == first_row_len for row in grid):
            return False
        for row in grid:
            if not all(isinstance(x, int) for x in row):
                return False
        return True

    @staticmethod
    def _flatten(matrix: List[List[int]]) -> List[int]:
        return [item for row in matrix for item in row]

    @staticmethod
    def _output_prefix(grid: List[List[int]]) -> str:
        if not DataProcessor._is_grid(grid) or not grid or not grid[0]:
            return "0 0 "
        # This implementation simplifies the one from the prompt context.
        # It's sufficient for reconstructing the answer string.
        return f"{len(grid)} {len(grid[0])} "

    @staticmethod
    def _grid_to_string(grid: List[List[int]]) -> str:
        if not DataProcessor._is_grid(grid):
            return ""
        return " ".join(map(str, DataProcessor._flatten(grid)))

    @staticmethod
    def _identity(grid): return grid
    @staticmethod
    def _rot90(grid): return [list(r) for r in zip(*grid[::-1])]
    @staticmethod
    def _rot180(grid): return [row[::-1] for row in grid[::-1]]
    @staticmethod
    def _rot270(grid): return [list(row[::-1]) for row in zip(*grid[::-1])][::-1]
    @staticmethod
    def _hmirror(grid): return grid[::-1]
    @staticmethod
    def _vmirror(grid): return [row[::-1] for row in grid]
    @staticmethod
    def _dmirror(grid): return [list(row) for row in zip(*grid)]
    @staticmethod
    def _cmirror(grid): return [list(row) for row in zip(*(r[::-1] for r in grid[::-1]))]

    @staticmethod
    def _get_symbols(task: Dict) -> List[int]:
        symbols = set()
        grids_to_check = []
        for ex in task.get('train', []):
            if isinstance(ex, dict):
                if 'input' in ex: grids_to_check.append(ex['input'])
                if 'output' in ex: grids_to_check.append(ex['output'])
        test_examples = task.get('test', [])
        if test_examples and isinstance(test_examples[0], dict) and 'input' in test_examples[0]:
            grids_to_check.append(test_examples[0]['input'])
        if test_examples and isinstance(test_examples[0], dict) and 'output' in test_examples[0]:
            grids_to_check.append(test_examples[0]['output'])
        for grid in grids_to_check:
            if DataProcessor._is_grid(grid):
                for row in grid:
                    symbols.update(row)
        return sorted(list(symbols))

    @staticmethod
    def _get_colormaps(n_colors: int, n_maps: int) -> List[List[int]]:
        MAX_SYMBOLS = 10
        base_colors = list(range(MAX_SYMBOLS))
        colormaps = []
        n_colors_to_permute = min(n_colors, MAX_SYMBOLS)
        if n_colors_to_permute <= 0:
            return [list(range(MAX_SYMBOLS))] * n_maps
        
        attempts = 0
        max_attempts = max(n_maps * 20, 1000)
        seen_maps = set()

        while len(colormaps) < n_maps and attempts < max_attempts:
            attempts += 1
            permuted_part = np.random.permutation(base_colors)[:n_colors_to_permute].tolist()
            map_tuple = tuple(permuted_part)
            
            if map_tuple not in seen_maps:
                seen_maps.add(map_tuple)
                full_map = list(permuted_part)
                remaining_symbols = [c for c in base_colors if c not in permuted_part]
                np.random.shuffle(remaining_symbols)
                full_map.extend(remaining_symbols)
                colormaps.append(full_map)
        
        while len(colormaps) < n_maps:
            if colormaps:
                colormaps.append(colormaps[np.random.randint(len(colormaps))])
            else:
                colormaps.append(list(range(MAX_SYMBOLS)))
                
        return colormaps

    @staticmethod
    def _parse_simple_grid_string(s: str) -> Optional[List[List[int]]]:
        """Parses a grid string like '000 010 000'."""
        try:
            rows_str = s.strip().split(' ')
            grid = [[int(c) for c in row] for row in rows_str]
            if not DataProcessor._is_grid(grid):
                return None
            return grid
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_prefixed_grid_string(s: str) -> Optional[List[List[int]]]:
        """Parses a grid string with a prefix like '... <h> <w> ... <grid_data>'."""
        try:
            parts = s.strip().replace('.', '').split()
            if len(parts) < 3: return None
            
            h = int(parts[1])
            w = int(parts[2])
            num_cells = h * w
            
            if len(parts) < num_cells + 2: return None
            
            grid_flat_str = parts[-num_cells:]
            grid_flat_int = [int(c) for c in grid_flat_str]
            
            grid = [grid_flat_int[i * w:(i + 1) * w] for i in range(h)]
            
            if not DataProcessor._is_grid(grid):
                return None
            return grid
        except (ValueError, TypeError, IndexError):
            return None

    @staticmethod
    def _reverse_str_to_json_dict_helper(prompt_in: str, answer: str) -> Optional[Dict]:
        """
        Robustly parses a prompt and its correct answer string back into a
        structured dictionary with integer grids, based on the documented format.
        """
        try:
            # 1. Split prompt into train and test sections
            prompt = prompt_in.replace("solve: ", "", 1).strip()
            if ". test tinput" not in prompt: return None
            train_part_str, test_part_str = prompt.split('. test tinput', 1)
            test_part_str = "tinput" + test_part_str # Add back the split key

            # 2. Parse training examples
            train_examples = []
            # remove "train " prefix and split by ". input"
            train_examples_str = train_part_str.replace("train ", "", 1).split('. input')
            for ex_str in train_examples_str:
                if ' output' not in ex_str: continue
                
                # remove index (e.g., "1 ", "2 ")
                in_str, out_str = re.sub(r'^\d+ ', '', ex_str).split(' output', 1)
                out_str = re.sub(r'^\d+ ', '', out_str)
                
                input_grid = DataProcessor._parse_simple_grid_string(in_str)
                output_grid = DataProcessor._parse_prefixed_grid_string(out_str)

                if input_grid and output_grid:
                    train_examples.append({"input": input_grid, "output": output_grid})

            # 3. Parse test input
            if ' toutput1' not in test_part_str: return None
            test_input_str = test_part_str.split(' toutput1')[0]
            test_input_str = re.sub(r'^\d+ ', '', test_input_str).strip()
            test_input_grid = DataProcessor._parse_simple_grid_string(test_input_str)
            if not test_input_grid: return None

            # 4. Parse the correct answer for test output
            test_output_grid = DataProcessor._parse_prefixed_grid_string(answer)
            if not test_output_grid: return None
            
            return {
                "train": train_examples,
                "test": [{"input": test_input_grid, "output": test_output_grid}]
            }
        except Exception:
            return None

    @staticmethod
    def normalize_string_content(text: str) -> str:
        # From old script
        if not isinstance(text, str):
            text = str(text)
        try:
            # Specific handling for '\N' and '\U' before general replacements
            text = text.replace('\\N', '\\\\N').replace('\\U', '\\\\U')

            replacements = {
                '\n': '\\n', # Replace actual newlines with escaped newlines
                '\r': '\\r',
                '\t': '\\t',
                # Control characters that might cause issues
                '\v': '\\v',
                '\f': '\\f',
                '\b': '\\b',
                '\a': '\\a',
                # Undo double escaping if string literals were already processed
                '\\\\n': '\\n',
                '\\\\r': '\\r',
                '\\\\t': '\\t',
                 # Null characters removal
                '\0': '',
                '\x00': '',
            }
            for old, new in replacements.items():
                text = text.replace(old, new)
            
            # Keep printable ASCII and common whitespace, remove others
            text = ''.join(ch for ch in text if ord(ch) >= 32 or ch in ('\n', '\r', '\t'))
            # Normalize multiple spaces/tabs within lines and strip leading/trailing whitespace from lines
            lines = text.splitlines() # Handles \n, \r, \r\n
            lines = [' '.join(line.split()) for line in lines] # Normalize spaces within each line
            text = '\n'.join(lines) # Rejoin with normalized newlines (will be \n)

        except Exception as e:
            logger.warning(f"Error normalizing string: '{text[:50]}...' - {str(e)}")
        return text

    @staticmethod
    def filter_arc_data_item(prompt: str, correct_answer: str) -> bool:
        # This function now uses the robust parser.
        if not prompt.startswith("solve: "):
            return True # Not an ARC item, pass through for now

        json_item = DataProcessor._reverse_str_to_json_dict_helper(prompt, correct_answer)
        if json_item is None:
            return False # Failed to parse
        return True
        
    def preprocess_function(self, examples: Dict[str, Any]) -> Dict[str, np.ndarray]:
        model_inputs = self.tokenizer(
            examples["prompt"],
            max_length=self.config.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="np"
        )
        
        labels = self.tokenizer(
            text_target=examples["correct_answer"],
            max_length=self.config.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        
        model_inputs["labels"] = labels["input_ids"]
        
        decoder_input_ids = shift_tokens_right(
            labels["input_ids"],
            self.config.pad_token_id,
            self.config.decoder_start_token_id
        )
        
        model_inputs["decoder_input_ids"] = np.asarray(decoder_input_ids)
        model_inputs["decoder_attention_mask"] = labels["attention_mask"]
        
        return model_inputs

    def apply_char_answer_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.config.get('char_answer_reversal_enabled', False) or \
           self.config.get('char_answer_reversal_fraction', 0.0) <= 0:
            return df

        augmented_rows = []
        num_rows_before = len(df)
        num_to_augment = int(num_rows_before * self.config.char_answer_reversal_fraction)

        if num_to_augment > 0 and num_rows_before > 0:
            sample_size = min(num_to_augment, num_rows_before)
            rows_to_augment_indices = np.random.choice(df.index, size=sample_size, replace=False)
            rows_to_augment_df = df.loc[rows_to_augment_indices]

            for _, row in rows_to_augment_df.iterrows():
                # Consistency with old script's conditions for skipping
                if any(token in row['prompt'] for token in ['multiple_choice:', '<answer>', 'reverse', 'reversed:']):
                    continue
                
                new_row = row.copy()
                new_row['prompt'] = f"reversed: {row['prompt']}" # Matches old script's prefix
                new_row['correct_answer'] = row['correct_answer'][::-1]
                augmented_rows.append(new_row)
        
        if augmented_rows:
            logger.info(f"Character Answer Reversal - Added: {len(augmented_rows)}, Original: {num_rows_before}")
            return pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)
        return df

    def apply_multi_answer_augmentation(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.config.get('multi_answer_aug_percent', 0.0) <= 0.0:
            return df

        aug_percent = self.config.multi_answer_aug_percent
        max_answers = self.config.get('multi_answer_max_answers', 2)

        augmented_rows = []
        num_to_augment = int(len(df) * aug_percent)
        
        if num_to_augment == 0:
            return df

        rows_to_augment_indices = np.random.choice(df.index, size=num_to_augment, replace=False)
        
        for index in rows_to_augment_indices:
            row = df.loc[index]
            
            json_item = self._reverse_str_to_json_dict_helper(row['prompt'], row['correct_answer'])
            if json_item is None or not json_item.get('test'):
                continue
            
            test_output_grid = json_item['test'][0]['output']
            if not self._is_grid(test_output_grid): continue

            geom_transforms = {
                'rot90': self._rot90, 'rot180': self._rot180, 'rot270': self._rot270,
                'hmirror': self._hmirror, 'vmirror': self._vmirror, 'dmirror': self._dmirror,
                'cmirror': self._cmirror
            }
            
            num_augs = np.random.randint(1, max_answers + 1)
            selected_geom_names = np.random.choice(list(geom_transforms.keys()), size=min(num_augs, len(geom_transforms)), replace=False).tolist()
            
            augmented_answers = []
            aug_descriptors = []

            task_symbols = self._get_symbols(json_item)
            color_maps = self._get_colormaps(len(task_symbols), len(selected_geom_names))

            for i, geom_name in enumerate(selected_geom_names):
                geom_func = geom_transforms[geom_name]
                color_map = color_maps[i]
                
                color_map_forward = {orig: color_map[orig] for orig in range(10)}
                grid_colored = [[color_map_forward.get(val, val) for val in r] for r in test_output_grid]
                
                final_grid = geom_func(grid_colored)
                
                # Reconstruct the answer string using the trusted format
                answer_str = self._output_prefix(final_grid) + self._grid_to_string(final_grid) + "."
                augmented_answers.append(answer_str.strip())
                aug_descriptors.append(f"{geom_name}_color")

            if not augmented_answers:
                continue
                
            all_answers = [row['correct_answer']] + augmented_answers
            np.random.shuffle(all_answers)
            
            combined_answer_str = "; ".join(all_answers)
            
            descriptor_str = " ".join(aug_descriptors)
            new_prompt = f"answer_augs {{{descriptor_str}}} {row['prompt']}"
            
            augmented_rows.append({'prompt': new_prompt, 'correct_answer': combined_answer_str})

        if augmented_rows:
            logger.info(f"Multi-Answer Augmentation - Added {len(augmented_rows)} samples.")
            return pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)

        return df

    def _mask_span(self, row: pd.Series) -> Optional[Union[Dict[str, str], List[Dict[str, str]]]]:
        if any(token in row['prompt'] for token in ['<answer>', 'select best:', 'candidate answers']):
            return None
            
        include_answer = np.random.random() < self.config.span_masking_include_answer_percent
        text = row["prompt"] + " " + row["correct_answer"] if include_answer else row["prompt"]
        
        words = text[self.config.span_masking_preprompt_length:].split()
        # In the old script, maskable_words were words if include_answer else words[:-1]
        # This was likely to avoid masking the *entire* answer if it was just one word and include_answer was false.
        # For consistency, adopting a similar strategy:
        if include_answer:
            maskable_words = words
        else:
            # If prompt is "P1 P2 P3" and answer is "A1", text is "P1 P2 P3 A1"
            # words becomes ["P1", "P2", "P3", "A1"]
            # If not including answer, we want to mask from "P1 P2 P3".
            # This logic needs to be based on the original prompt length if not including answer.
            prompt_words = row["prompt"][self.config.span_masking_preprompt_length:].split()
            maskable_words = prompt_words

        if not maskable_words: return None

        # Handle sequential_parts_split
        if self.config.get('sequential_parts_split', 0) > 1:
            sequential_parts_split = self.config.sequential_parts_split
            part_length = math.ceil(len(maskable_words) / sequential_parts_split) # Ensure all parts are covered
            if part_length == 0: return None

            augmented_data_list = []
            for i in range(sequential_parts_split):
                start_index = i * part_length
                end_index = min((i + 1) * part_length, len(maskable_words))
                if start_index >= end_index: continue # Skip empty parts

                masked_segment_words = maskable_words[start_index:end_index]
                masked_text_segment = " ".join(masked_segment_words)
                if not masked_text_segment.strip(): continue

                # Reconstruct the prompt with <answer> token
                # Original words (full text if include_answer, or just prompt words if not)
                # Need to be careful: `words` is from combined text, `maskable_words` is the part we operate on.
                # `new_words` should be based on `words` (the full original text split)
                
                current_text_words = words.copy() # These are from text = prompt + " " + answer (if included)
                
                # The start_index and end_index for masking are relative to maskable_words.
                # If maskable_words came only from prompt, this is fine.
                # If maskable_words came from prompt+answer, also fine.

                # The words to replace are within the `maskable_words` list.
                # We need to map these indices back to the `text.split()` if `maskable_words` was a sub-part.
                # However, current logic has `words` as the source for `maskable_words`.
                # `text[:preprompt_length]` + `words` is the original text.
                
                temp_maskable_words = maskable_words.copy()
                temp_maskable_words[start_index:end_index] = ["<answer>"]
                
                # Reconstruct the full text using original preprompt and the modified maskable_words section
                new_full_text_masked = text[:self.config.span_masking_preprompt_length] + \
                                       (" " if self.config.span_masking_preprompt_length > 0 and maskable_words else "") + \
                                       " ".join(temp_maskable_words)
                
                # If not include_answer, and answer was part of original `text` (via `words`), add it back unmasked
                if not include_answer and include_answer==False: # Check explicit False
                    # This case implies `maskable_words` was `prompt_words`.
                    # `text` was `row["prompt"]`. `words` was `row["prompt"].split()`.
                    # `new_full_text_masked` is the masked prompt.
                    # We need to append the original answer if it was not part of `maskable_words`.
                    # This logic seems okay as `new_full_text_masked` is based on `text` which was already set to prompt-only.
                    pass


                new_prompt = new_full_text_masked + " What is <answer>?"
                augmented_data_list.append({"prompt": new_prompt, "correct_answer": masked_text_segment})
            return augmented_data_list if augmented_data_list else None
        else: # Original logic for non-sequential split
            min_span = int(len(maskable_words) * self.config.span_masking_min_percent)
            max_span = int(len(maskable_words) * self.config.span_masking_max_percent)
            if min_span > max_span : max_span = min_span
            if max_span == 0 and min_span == 0 and len(maskable_words) > 0: max_span = 1 # mask at least one word if possible
            elif max_span == 0 and min_span == 0 and len(maskable_words) == 0: return None


            if max_span == 0 : return None # Avoid issues if no maskable length
            span_length = np.random.randint(min_span, max_span + 1)
            
            if span_length == 0 and len(maskable_words) > 0:
                 if max_span > 0: span_length = 1
                 else: return None
            elif span_length == 0 and len(maskable_words) == 0:
                 return None

            start_index = np.random.randint(0, max(1, len(maskable_words) - span_length + 1))
            
            masked_text_segment = " ".join(maskable_words[start_index:start_index + span_length])
            if not masked_text_segment.strip(): return None
                
            temp_maskable_words = maskable_words.copy()
            temp_maskable_words[start_index:start_index + span_length] = ["<answer>"]

            new_full_text_masked = text[:self.config.span_masking_preprompt_length] + \
                                   (" " if self.config.span_masking_preprompt_length > 0 and maskable_words else "") + \
                                   " ".join(temp_maskable_words)
            
            new_prompt = new_full_text_masked + " What is <answer>?"
            return {"prompt": new_prompt, "correct_answer": masked_text_segment}

    def apply_span_masking(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.config.apply_span_masking:
            return df
            
        augmented_rows = []
        skipped_count = 0
        augmented_count_total = 0

        for _, row in df.iterrows():
            if np.random.random() < self.config.span_masking_apply_percentage:
                masked_output = self._mask_span(row) # Can be dict or list of dicts
                if masked_output:
                    if isinstance(masked_output, list): # From sequential_parts_split
                        if masked_output: # if the list is not empty
                            # Sample `augmentation_count` items from the list of generated parts
                            num_to_sample = min(len(masked_output), self.config.span_masking_augmentation_count)
                            if num_to_sample > 0:
                                sampled_parts = np.random.choice(masked_output, size=num_to_sample, replace=False).tolist()
                                augmented_rows.extend(sampled_parts)
                                augmented_count_total += len(sampled_parts)
                            else:
                                skipped_count +=1 # No parts to sample
                        else:
                            skipped_count +=1 # Empty list returned
                    else: # Single dict from non-sequential split
                        augmented_rows.extend([masked_output] * self.config.span_masking_augmentation_count)
                        augmented_count_total += self.config.span_masking_augmentation_count
                else:
                    skipped_count +=1 # _mask_span returned None
        
        if augmented_rows:
            logger.info(f"Span Masking - Augmented samples added: {augmented_count_total}, Skipped applications: {skipped_count}, Total after: {len(df) + len(augmented_rows)}")
            return pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)
        logger.info(f"Span Masking - No samples augmented. Skipped applications: {skipped_count}")
        return df

    def apply_word_reversals(self, df: pd.DataFrame) -> pd.DataFrame:
        if not any([self.config.get('word_prompt_reversal_fraction', 0.0) > 0, 
                   self.config.get('word_answer_reversal_fraction', 0.0) > 0,
                   self.config.get('word_both_reversal_fraction', 0.0) > 0]):
            return df
            
        augmented_rows = []
        prompt_count, answer_count, both_count, skipped_count = 0, 0, 0, 0

        for _, row in df.iterrows():
            # Consistent skipping logic with old script
            should_skip = any(token in row['prompt'] for token in ['<answer>', 'select best:', 'candidate answers', 'reversed:']) # added 'reversed:'

            if not should_skip and np.random.random() < self.config.get('word_prompt_reversal_fraction', 0.0):
                words = row['prompt'].split()
                # Old script prefix: "prompt reversed:" New script prefix: "prompt words reversed:"
                # Using new script's prefix as it's more descriptive.
                augmented_rows.append({"prompt": f"prompt words reversed: {' '.join(words[::-1])}", "correct_answer": row['correct_answer']})
                prompt_count +=1
            elif should_skip and np.random.random() < self.config.get('word_prompt_reversal_fraction', 0.0) : skipped_count+=1
            
            if not should_skip and np.random.random() < self.config.get('word_answer_reversal_fraction', 0.0):
                words = row['correct_answer'].split()
                # Old script prefix: "answer reversed:" New script prefix: "answer words reversed:"
                augmented_rows.append({"prompt": f"answer words reversed: {row['prompt']}", "correct_answer": ' '.join(words[::-1])})
                answer_count +=1
            elif should_skip and np.random.random() < self.config.get('word_answer_reversal_fraction', 0.0) : skipped_count+=1

            if not should_skip and np.random.random() < self.config.get('word_both_reversal_fraction', 0.0):
                prompt_words = row['prompt'].split(); answer_words = row['correct_answer'].split()
                # Old script prefix: "both reversed:" New script prefix: "both words reversed:"
                augmented_rows.append({"prompt": f"both words reversed: {' '.join(prompt_words[::-1])}", "correct_answer": ' '.join(answer_words[::-1])})
                both_count +=1
            elif should_skip and np.random.random() < self.config.get('word_both_reversal_fraction', 0.0) : skipped_count+=1

        if augmented_rows:
            logger.info(f"Word Reversals - Prompt: {prompt_count}, Answer: {answer_count}, Both: {both_count}, Skipped: {skipped_count}")
            return pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)
        logger.info(f"Word Reversals - No samples augmented. Skipped: {skipped_count}")
        return df
    
    def apply_span_corruption(self, df: pd.DataFrame) -> pd.DataFrame:
        # Check if main probability is zero
        if self.config.get('span_corruption_probability', 0.0) <= 0:
            return df
            
        augmented_rows = []
        # The config has `span_corruption_augmentation_probability` which seems to be the old `augmentation_probability`
        # for choosing *which rows* to apply corruption to.
        # The new code had `span_corruption_application_fraction` in comments, which should be this.
        application_fraction = self.config.get('span_corruption_augmentation_probability', 0.1) # Default from config
        if application_fraction <= 0:
            return df

        for _, row in df.iterrows():
            if np.random.random() < application_fraction:
                # Corrupt prompt, use original prompt as target for the corrupted parts
                corrupted_prompt, target_spans_from_prompt = self._corrupt_text(row['prompt'])
                if corrupted_prompt != row['prompt']: # Only add if corruption happened
                    augmented_rows.append({'prompt': corrupted_prompt, 'correct_answer': target_spans_from_prompt})
                
                # Corrupt answer, use original answer as target for the corrupted parts
                # This creates a task: "corrupted_answer -> spans_from_original_answer"
                corrupted_answer_as_prompt, target_spans_from_answer = self._corrupt_text(row['correct_answer'])
                if corrupted_answer_as_prompt != row['correct_answer']: # Only add if corruption happened
                    augmented_rows.append({'prompt': corrupted_answer_as_prompt, 'correct_answer': target_spans_from_answer})
        
        if augmented_rows:
            logger.info(f"Span Corruption - Added {len(augmented_rows)} samples.")
            return pd.concat([df, pd.DataFrame(augmented_rows)], ignore_index=True)
        return df
    
    def _corrupt_text(self, text: str) -> Tuple[str, str]:
        # Using the tokenizer passed during DataProcessor initialization
        tokens = self.tokenizer.tokenize(text)
        if not tokens: return text, text # Return original if no tokens
            
        num_tokens = len(tokens)
        # `span_corruption_probability` is the T5 paper's "probability p that a token is part of a masked span"
        target_corrupt_tokens = int(num_tokens * self.config.span_corruption_probability) 
        if target_corrupt_tokens == 0 and num_tokens > 0 : # if prob is low but tokens exist, try to corrupt at least 1 if mean_length allows
            if self.config.span_corruption_mean_length > 0: target_corrupt_tokens = 1
            else: return text, text
        elif target_corrupt_tokens == 0:
            return text, text


        mask = np.zeros(num_tokens, dtype=bool)
        spans_indices = [] # List of (start, end) token indices for masked spans
        
        current_masked_count = 0
        while current_masked_count < target_corrupt_tokens:
            span_length = np.random.poisson(self.config.span_corruption_mean_length)
            span_length = max(1, span_length) # Span length must be at least 1
            
            # Ensure span_length doesn't exceed remaining tokens or available unmasked budget
            span_length = min(span_length, num_tokens - current_masked_count)
            if current_masked_count + span_length > target_corrupt_tokens:
                span_length = target_corrupt_tokens - current_masked_count

            if span_length <= 0: break # No more tokens to mask or budget exhausted

            # Find valid start positions for a span of this length (unmasked region)
            conv_input = (~mask).astype(int)
            if len(conv_input) < span_length: break # Not enough space left for such a span
            
            # Possible start indices for a continuous block of `span_length` False values in `mask`
            possible_starts = np.where(np.convolve(conv_input, np.ones(span_length, dtype=int), mode='valid') == span_length)[0]
            
            if possible_starts.size == 0: break # No place to put this span
                
            start_idx = np.random.choice(possible_starts)
            mask[start_idx : start_idx + span_length] = True
            spans_indices.append((start_idx, start_idx + span_length))
            current_masked_count += span_length
        
        if not spans_indices: return text, text

        spans_indices.sort() # Sort by start index
        
        corrupted_tokens_list = []
        target_tokens_list = [] # This will be "<extra_id_0> span1 <extra_id_1> span2 ..."
        
        last_idx = 0
        for i, (start, end) in enumerate(spans_indices):
            corrupted_tokens_list.extend(tokens[last_idx:start]) # Add unmasked tokens
            corrupted_tokens_list.append(f"<extra_id_{i}>")      # Add sentinel
            
            target_tokens_list.append(f"<extra_id_{i}>")         # Sentinel for target
            target_tokens_list.extend(tokens[start:end])         # The actual masked span for target
            last_idx = end
            
        corrupted_tokens_list.extend(tokens[last_idx:]) # Add any remaining unmasked tokens at the end
        target_tokens_list.append(f"<extra_id_{len(spans_indices)}>") # Final sentinel for target
        
        corrupted_text_output = self.tokenizer.convert_tokens_to_string(corrupted_tokens_list)
        target_text_output = self.tokenizer.convert_tokens_to_string(target_tokens_list)
        
        return corrupted_text_output, target_text_output

class StochasticWeightPerturbation:
    def __init__(self, config: DictConfig):
        global logger 

        self.enabled = config.get('use_swp', False)
        self.steps = config.get('swp_steps', 1)  
        self.ratio = config.get('swp_ratio', 0.01) 
        
        raw_tensor_perturb_prob = config.get('swp_tensor_perturb_prob', 1.0)

        if not isinstance(self.steps, int) or self.steps <= 0:
            logger.warning(
                f"SWP: swp_steps ({self.steps}) is invalid, must be a positive integer. Setting to 1."
            )
            self.steps = 1
        
        if not isinstance(raw_tensor_perturb_prob, (float, int)) or not (0.0 <= raw_tensor_perturb_prob <= 1.0):
            logger.warning(
                f"SWP: swp_tensor_perturb_prob ({raw_tensor_perturb_prob}) is invalid. "
                f"Must be a float in [0.0, 1.0]. Clamping to range [0.0, 1.0]."
            )
            self.tensor_perturb_prob = float(jnp.clip(float(raw_tensor_perturb_prob), 0.0, 1.0))
        else:
            self.tensor_perturb_prob = float(raw_tensor_perturb_prob)

        if self.enabled and self.tensor_perturb_prob == 0.0:
            logger.warning(
                "SWP: swp_tensor_perturb_prob is 0.0. "
                "SWP might be enabled, but no tensors will actually be perturbed."
            )
        if self.enabled:
             logger.info(f"SWP enabled: steps={self.steps}, ratio={self.ratio}, tensor_perturb_prob={self.tensor_perturb_prob}")

    @partial(jax.jit, static_argnums=(0,))
    def apply(self, params: Any, step: int, rng: jax.random.PRNGKey, learning_rate: float) -> Any:
        if not self.enabled:
            return params

        if self.tensor_perturb_prob == 1.0:
            rng_condition, rng_values = jax.random.split(rng)
            apply_swp_globally = jax.random.uniform(rng_condition) < (1.0 / self.steps if self.steps > 0 else 0.0) # Avoid div by zero

            def _perturb_all_tensors_branch(p_params_branch):
                perturbation_scale = learning_rate * self.ratio
                tree_def = jax.tree_structure(p_params_branch)
                num_leaves = tree_def.num_leaves
                value_keys_flat = jax.random.split(rng_values, num_leaves)
                value_keys_tree = jax.tree_unflatten(tree_def, value_keys_flat)
                def add_perturbation(param_leaf, value_key_leaf):
                    return param_leaf + jax.random.uniform(
                        value_key_leaf, 
                        shape=param_leaf.shape, 
                        minval=-perturbation_scale, 
                        maxval=perturbation_scale,
                        dtype=param_leaf.dtype # Ensure perturbation matches param dtype
                    )
                return jax.tree_map(add_perturbation, p_params_branch, value_keys_tree)

            return jax.lax.cond(apply_swp_globally, _perturb_all_tensors_branch, lambda p: p, params)
        else:
            rng_condition, rng_control, rng_values = jax.random.split(rng, 3)
            apply_swp_globally = jax.random.uniform(rng_condition) < (1.0 / self.steps if self.steps > 0 else 0.0)

            def _perturb_selected_tensors_branch(p_params_branch):
                perturbation_scale = learning_rate * self.ratio
                tree_def = jax.tree_structure(p_params_branch)
                num_leaves = tree_def.num_leaves
                decision_keys_flat = jax.random.split(rng_control, num_leaves)
                decision_keys_tree = jax.tree_unflatten(tree_def, decision_keys_flat)
                value_keys_flat = jax.random.split(rng_values, num_leaves)
                value_keys_tree = jax.tree_unflatten(tree_def, value_keys_flat)

                def maybe_add_perturbation(param_leaf, decision_key_leaf, value_key_leaf):
                    should_perturb_this_tensor = jax.random.uniform(decision_key_leaf) < self.tensor_perturb_prob
                    def perturb_it(p_leaf_inner):
                        return p_leaf_inner + jax.random.uniform(
                            value_key_leaf, 
                            shape=p_leaf_inner.shape, 
                            minval=-perturbation_scale, 
                            maxval=perturbation_scale,
                            dtype=p_leaf_inner.dtype # Ensure perturbation matches param dtype
                        )
                    return jax.lax.cond(should_perturb_this_tensor, perturb_it, lambda p_id: p_id, param_leaf)
                return jax.tree_map(maybe_add_perturbation, p_params_branch, decision_keys_tree, value_keys_tree)
            return jax.lax.cond(apply_swp_globally, _perturb_selected_tensors_branch, lambda p: p, params)


def shift_tokens_right(input_ids: np.ndarray, pad_token_id: int, decoder_start_token_id: int) -> np.ndarray:
    shifted_input_ids = np.zeros_like(input_ids)
    shifted_input_ids[:, 1:] = input_ids[:, :-1]
    shifted_input_ids[:, 0] = decoder_start_token_id
    shifted_input_ids = np.where(shifted_input_ids == -100, pad_token_id, shifted_input_ids) # Ensure -100 (masked) is replaced by pad_token_id
    return shifted_input_ids


def create_learning_rate_schedule(
    train_ds_size: int, train_batch_size: int, num_epochs: int, # num_epochs here is specific to this schedule's scope
    warmup_steps: int, learning_rate: float, reset_each_epoch: bool = False
) -> Any:
    steps_per_epoch = train_ds_size // train_batch_size
    if steps_per_epoch == 0 and train_ds_size > 0: 
        steps_per_epoch = 1
        logger.warning(f"Dataset size ({train_ds_size}) < batch size ({train_batch_size}). Setting steps_per_epoch to 1 for LR schedule.")
    elif steps_per_epoch == 0: # No steps if dataset is empty
        logger.warning("No steps per epoch for LR schedule (train_ds_size or train_batch_size is 0). Returning dummy schedule.")
        return lambda step: jnp.array(0.0, dtype=jnp.float32)


    if reset_each_epoch:
        # Schedule is for a single epoch's worth of steps
        num_train_steps_per_epoch = steps_per_epoch 
        warmup_fn_epoch = optax.linear_schedule(init_value=0.0, end_value=learning_rate, transition_steps=warmup_steps)
        # Ensure decay_steps is at least 1 to avoid error in linear_schedule if num_train_steps_per_epoch - warmup_steps <= 0
        decay_steps = max(1, num_train_steps_per_epoch - warmup_steps)
        decay_fn_epoch = optax.linear_schedule(init_value=learning_rate, end_value=0, transition_steps=decay_steps)
        
        schedule_fn_epoch = optax.join_schedules(schedules=[warmup_fn_epoch, decay_fn_epoch], boundaries=[warmup_steps])
        
        def reset_schedule_fn(step): # step is the step number within the current epoch
            # Ensure step passed to schedule_fn_epoch is within its defined range [0, num_train_steps_per_epoch-1]
            # step % steps_per_epoch is correct if steps_per_epoch > 0
            step_in_schedule = step % steps_per_epoch if steps_per_epoch > 0 else 0
            return schedule_fn_epoch(step_in_schedule)
        return reset_schedule_fn
    else:
        # Global schedule across all epochs passed to this function
        num_train_steps = steps_per_epoch * num_epochs
        if num_train_steps == 0: # Handle case where total steps are 0
             logger.warning("Total train steps for LR schedule is 0. Returning dummy schedule.")
             return lambda step: jnp.array(0.0, dtype=jnp.float32)

        warmup_fn = optax.linear_schedule(init_value=0.0, end_value=learning_rate, transition_steps=warmup_steps)
        decay_steps = max(1, num_train_steps - warmup_steps)
        decay_fn = optax.linear_schedule(init_value=learning_rate, end_value=0, transition_steps=decay_steps)
        return optax.join_schedules(schedules=[warmup_fn, decay_fn], boundaries=[warmup_steps])


def create_train_state(
    model: FlaxAutoModelForSeq2SeqLM, learning_rate_fn: Any,
    config: DictConfig, dropout_rng: jax.random.PRNGKey
) -> TrainState:
    def decay_mask_fn(params):
        flat_params = traverse_util.flatten_dict(params)
        layer_norm_candidates = ["layernorm", "layer_norm", "ln"]
        # Correctly identify 2-tuple representing (layer_name, param_name) for layer norm params
        layer_norm_named_params = set()
        for path, _ in flat_params.items():
            if len(path) >=2: # Ensure path has at least two components (e.g., ('LayerNorm', 'bias'))
                # Check if any candidate name is in the layer's name (path[-2])
                if any(ln_name in path[-2].lower() for ln_name in layer_norm_candidates):
                    layer_norm_named_params.add(path[-2:]) # Add (layer_name, param_name)

        flat_mask = {path: (path[-1] != "bias" and path[-2:] not in layer_norm_named_params) for path in flat_params}
        return traverse_util.unflatten_dict(flat_mask)
    
    optimizer = optax.adamw(
        learning_rate=learning_rate_fn, b1=config.adam_beta1, b2=config.adam_beta2,
        eps=config.adam_epsilon, weight_decay=config.weight_decay, mask=decay_mask_fn,
    )
    return TrainState.create(apply_fn=model.__call__, params=model.params, tx=optimizer, dropout_rng=dropout_rng)


def train_step(
    state: TrainState,
    batch: Dict[str, jnp.ndarray],
    config: DictConfig,
    learning_rate_fn: Any, # This is the per-step LR value or schedule for the *current epoch*
    swp: Optional[StochasticWeightPerturbation] = None
) -> Tuple[TrainState, Dict[str, float]]:
    # dropout_rng is for this step, new_dropout_rng will be stored in the new state for the next step.
    dropout_rng, new_dropout_rng = jax.random.split(state.dropout_rng)
    labels = batch.pop("labels") # Remove labels before passing batch to model
    decoder_attention_mask = batch["decoder_attention_mask"] # Keep for loss calculation

    def compute_loss(params):
        # ++ MODIFIED: Split dropout_rng for layer dropout and model's internal dropout
        layer_dropout_rng, model_dropout_rng = jax.random.split(dropout_rng)
        
        # Conditionally apply layer dropout. The Python `if` is fine as the config value is static for JIT.
        params_for_forward_pass = params
        if config.get('layer_dropout_rate', 0.0) > 0.0:
            params_for_forward_pass = _apply_layer_dropout_to_params(
                params, config, layer_dropout_rng
            )
        
        # `dropout_rng` is replaced with `model_dropout_rng` to not reuse the key.
        logits = state.apply_fn(**batch, params=params_for_forward_pass, dropout_rng=model_dropout_rng, train=True)[0]
        
        vocab_size = logits.shape[-1]
        confidence = 1.0 - config.label_smoothing_factor
        low_confidence = (1.0 - confidence) / (vocab_size - 1)
        
        # Add epsilon to prevent log(0)
        epsilon = 1e-20 
        normalizing_constant = -(
            confidence * jnp.log(confidence + epsilon) +
            (vocab_size - 1) * low_confidence * jnp.log(low_confidence + epsilon)
        )

        soft_labels = onehot(labels, vocab_size, on_value=confidence, off_value=low_confidence)
        loss_value = optax.softmax_cross_entropy(logits, soft_labels)
        loss_value = loss_value - normalizing_constant 

        loss_value = loss_value * decoder_attention_mask
        loss_value = loss_value.sum()
        num_actual_labels = decoder_attention_mask.sum()
        return loss_value, num_actual_labels

    grad_fn = jax.value_and_grad(compute_loss, has_aux=True)
    (loss, num_labels), grad = grad_fn(state.params)

    num_labels = jax.lax.psum(num_labels, axis_name="batch")
    loss = jax.lax.psum(loss, axis_name="batch")
    grad = jax.lax.psum(grad, axis_name="batch")
    
    # Normalize by global num_labels
    # Ensure num_labels is float for division and prevent division by zero
    effective_num_labels = jnp.maximum(num_labels, 1.0).astype(jnp.float32)
    loss = loss / effective_num_labels
    grad = jax.tree_map(lambda g: g / effective_num_labels, grad)

    new_state = state.apply_gradients(grads=grad, dropout_rng=new_dropout_rng)

    current_lr_val = learning_rate_fn(state.step % (config.max_source_length // (config.per_device_train_batch_size * jax.device_count())) if config.reset_lr_each_epoch else state.step)


    if config.use_swp and swp is not None:
        # SWP uses global step `state.step` for its periodicity.
        # RNG key for SWP should be derived safely. Folding into `new_dropout_rng` is fine.
        swp_rng_key = jax.random.fold_in(new_dropout_rng, state.step) # Fold with global step for unique key
        
        # The LR passed to SWP should be the current actual learning rate.
        # `learning_rate_fn` here depends on how it's constructed:
        # If reset_lr_each_epoch=True, `learning_rate_fn` is the schedule for the current epoch,
        # so `state.step` needs to be modulus `steps_per_epoch` for it.
        # If reset_lr_each_epoch=False, `learning_rate_fn` is global, so `state.step` is fine.
        
        # `state.step` is the global step count across all epochs/files.
        # If LR resets each epoch, `learning_rate_fn` expects step *within* that epoch.
        # This requires `steps_per_epoch_current_file` to be available or calculated.
        # For simplicity, we'll assume `learning_rate_fn` passed to `train_step` is already correctly
        # configured to take the global `state.step` or a per-epoch step if p_train_step is redefined per epoch.
        # The current `p_train_step` gets `current_lr_fn` which is already per-epoch if reset_lr_each_epoch.
        # So `learning_rate_fn(state.step)` might be wrong if `learning_rate_fn` expects per-epoch step.
        
        # Let's get the LR directly for SWP:
        actual_current_lr = current_lr_val # Use the already calculated LR for the current global step

        perturbed_params = swp.apply(
            params=new_state.params,
            step=state.step, # Global step for SWP's internal step counter
            rng=swp_rng_key,
            learning_rate=actual_current_lr # Pass the actual current LR
        )
        new_state = new_state.replace(params=perturbed_params)

    metrics = {"loss": loss, "learning_rate": current_lr_val}
    return new_state, metrics


def save_checkpoint(
    model: FlaxAutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    state: TrainState, # Assuming TrainState is the type for state
    output_dir: str,
    epoch: int,
    current_step: int
) -> None:
    print(f"Saving checkpoint for epoch {epoch} and step {current_step}")
    print(f"Saving to {output_dir}")
    
    # Get params from state, assuming state.params are replicated
    params_to_save = jax.device_get(jax.tree_util.tree_map(lambda x: x[0], state.params))
    
    # model.save_pretrained and tokenizer.save_pretrained will create the output_dir if it doesn't exist.
    model.save_pretrained(output_dir, params=params_to_save)
    tokenizer.save_pretrained(output_dir)
    print(f"Checkpoint successfully saved to {output_dir}")


def data_loader(
    rng: jax.random.PRNGKey, dataset: Dataset,
    batch_size: int, shuffle: bool = False, drop_last: bool = True
) -> Generator[Dict[str, np.ndarray], None, None]:
    if shuffle:
        # Use numpy for permutation if on CPU for large datasets, JAX for on-device
        if len(dataset) > 10**6 and jax.default_backend() == 'cpu': # Heuristic
             perm_indices = np.random.RandomState(key_to_int_seed(rng)).permutation(len(dataset))
        else:
             perm_indices = np.asarray(jax.random.permutation(rng, len(dataset)))
    else:
        perm_indices = np.arange(len(dataset))
    
    if drop_last:
        num_steps = len(dataset) // batch_size
        if num_steps == 0:
            if len(dataset) > 0: logger.warning(f"Dataset size ({len(dataset)}) is smaller than batch size ({batch_size}). No batches yielded due to drop_last=True.")
            return
        processed_indices = perm_indices[:num_steps * batch_size]
        batch_indices_reshaped = processed_indices.reshape((num_steps, batch_size))
    else: # math.ceil equivalent
        num_steps = (len(dataset) + batch_size - 1) // batch_size
        if num_steps == 0 and len(dataset) > 0:
             logger.warning(f"Dataset size ({len(dataset)}) > 0 but num_steps is 0 with batch_size ({batch_size}) and drop_last=False. This shouldn't happen.")
             return
        elif num_steps == 0: return

        # np.array_split handles uneven splits
        batch_indices_reshaped = np.array_split(perm_indices, num_steps)
        # Filter out empty arrays that can result from array_split if len(dataset) is very small
        batch_indices_reshaped = [b for b in batch_indices_reshaped if len(b) > 0]


    for idx_group in batch_indices_reshaped:
        batch_data = dataset[idx_group.tolist()] # Ensure idx_group is list for advanced indexing
        yield {k: np.array(v) for k, v in batch_data.items()}

def key_to_int_seed(key): # Helper for numpy random state from JAX key
    return int(jax.random.fold_in(key, 0)[0])


def load_extra_datasets(config: DictConfig, main_size: int, data_processor: DataProcessor) -> List[pd.DataFrame]:
    extra_dfs = []
    for extra_dataset_cfg in config.get('extra_datasets', []):
        filename = extra_dataset_cfg.get('filename')
        percentage = extra_dataset_cfg.get('percentage', 0.0)
        
        if not filename or percentage <= 0: continue
            
        num_samples = int(main_size * percentage)
        if num_samples == 0 : continue

        logger.info(f"Loading {num_samples} samples from {filename} ({percentage*100:.2f}%)")
        
        try:
            df = pd.read_csv(filename) # Assuming simple CSV for extras
            df = df[['prompt', 'correct_answer']] # Ensure required columns

            # ++ ADDED: Normalization for extra datasets
            df['prompt'] = df['prompt'].fillna('').astype(str).apply(data_processor.normalize_string_content)
            df['correct_answer'] = df['correct_answer'].fillna('').astype(str).apply(data_processor.normalize_string_content)
            df = df.dropna().reset_index(drop=True)


            if len(df) > num_samples:
                df = df.sample(n=num_samples, random_state=config.seed) # Use main seed for consistency
            elif len(df) == 0:
                logger.warning(f"Extra dataset {filename} is empty after loading/filtering.")
                continue
            extra_dfs.append(df)
            logger.info(f"Added {len(df)} samples from {filename}")
        except Exception as e:
            logger.warning(f"Failed to load or process {filename}: {e}")
    return extra_dfs


@hydra.main(version_base=None, config_path=".", config_name="training_config")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if jax.process_index() == 0 else logging.ERROR,
    )
    if jax.process_index() == 0: logger.info(OmegaConf.to_yaml(cfg))
    logger.info(f"JAX process: {jax.process_index()} / {jax.process_count()}, Devices: {jax.device_count()}, Local Devices: {jax.local_device_count()}")
    
    hf_config_path = cfg.config_name or cfg.model_name_or_path
    hf_config = AutoConfig.from_pretrained(hf_config_path, cache_dir=cfg.cache_dir, use_auth_token=cfg.use_auth_token)
    
    tokenizer_path = cfg.tokenizer_name or cfg.model_name_or_path
    sp_model_kwargs = {}
    if cfg.tokenizer_dropout.get('enabled', False) and cfg.tokenizer_dropout.get('rate', 0.0) > 0.0:
        sp_model_kwargs = {"enable_sampling": True, "alpha": cfg.tokenizer_dropout.rate}
        logger.info(f"Tokenizer BPE dropout enabled with rate (alpha): {cfg.tokenizer_dropout.rate}. Passing sp_model_kwargs: {sp_model_kwargs}")

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, use_fast=cfg.use_fast_tokenizer, cache_dir=cfg.cache_dir,
        use_auth_token=cfg.use_auth_token, **(sp_model_kwargs if sp_model_kwargs else {})
    )
    
    model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
        cfg.model_name_or_path, config=hf_config, seed=cfg.seed, dtype=getattr(jnp, cfg.dtype), use_auth_token=cfg.use_auth_token
    )
    if cfg.gradient_checkpointing: model.enable_gradient_checkpointing()
    
    cfg.pad_token_id = hf_config.pad_token_id if hf_config.pad_token_id is not None else tokenizer.pad_token_id
    if cfg.pad_token_id is None: raise ValueError("pad_token_id is None in model config and tokenizer.")
    hf_config.pad_token_id = cfg.pad_token_id # Ensure consistency

    cfg.decoder_start_token_id = getattr(hf_config, 'decoder_start_token_id', None)
    if cfg.decoder_start_token_id is None:
        cfg.decoder_start_token_id = getattr(hf_config, 'bos_token_id', cfg.pad_token_id)
    logger.info(f"Using pad_token_id: {cfg.pad_token_id}, decoder_start_token_id: {cfg.decoder_start_token_id}")

    data_processor = DataProcessor(tokenizer, cfg)
    
    global_train_batch_size = cfg.per_device_train_batch_size * jax.device_count()
    if global_train_batch_size == 0:
        raise ValueError("global_train_batch_size is 0. Check per_device_train_batch_size and device count.")

    rng = jax.random.PRNGKey(cfg.seed)
    rng, dropout_rng_seed = jax.random.split(rng)
    
    # Initial LR function for TrainState creation (uses estimated size)
    _initial_lr_fn_for_state_train_ds_size = cfg.max_train_samples or 500000 
    try:
        first_train_file_path_to_check = f"{cfg.train_file_prefix}1.csv.gz" # Simple check for file 1
        if os.path.exists(first_train_file_path_to_check):
             _initial_lr_fn_for_state_train_ds_size = pd.read_csv(first_train_file_path_to_check, usecols=['prompt']).shape[0]
    except Exception as e:
        logger.warning(f"Could not estimate size from first dataset file for initial LR: {e}")

    if not cfg.reset_lr_each_epoch:
        logger.info(f"Creating global learning rate schedule (not resetting each epoch) using estimated ds_size: {_initial_lr_fn_for_state_train_ds_size}, total_epochs_for_schedule: {cfg.num_epochs * cfg.corpus_repeats}")
        total_file_processing_events_for_lr = cfg.num_epochs * cfg.corpus_repeats # This is N in "N * steps_per_file"
        _initial_lr_fn_for_state = create_learning_rate_schedule(
            train_ds_size=_initial_lr_fn_for_state_train_ds_size, 
            train_batch_size=global_train_batch_size,
            num_epochs=total_file_processing_events_for_lr, # Total file segments the schedule covers
            warmup_steps=cfg.warmup_steps,
            learning_rate=cfg.learning_rate,
            reset_each_epoch=False
        )
    else:
        _initial_lr_fn_for_state = create_learning_rate_schedule(
            train_ds_size=_initial_lr_fn_for_state_train_ds_size,
            train_batch_size=global_train_batch_size,
            num_epochs=1, # Schedule is for a single file/epoch processing
            warmup_steps=cfg.warmup_steps,
            learning_rate=cfg.learning_rate,
            reset_each_epoch=True
        )

    state = create_train_state(model, _initial_lr_fn_for_state, cfg, dropout_rng_seed)
    state = state.replicate()
    
    num_files_per_corpus_pass = cfg.num_epochs
    total_file_processing_events = num_files_per_corpus_pass * cfg.corpus_repeats
    
    # Initialize dataset order for random file selection
    if cfg.random_dataset_order:
        if not hasattr(main, "_dataset_order_init_done"):
            main._dataset_order = list(range(cfg.num_dataset_files))
            np_rng_for_shuffle = np.random.RandomState(cfg.seed)
            np_rng_for_shuffle.shuffle(main._dataset_order)
            main._dataset_order_init_done = True
            logger.info(f"Initial dataset order shuffled (first 10): {main._dataset_order[:min(10, len(main._dataset_order))]}")
    else: # Sequential order
        main._dataset_order = list(range(cfg.num_dataset_files))
        logger.info(f"Using sequential dataset order (first 10): {main._dataset_order[:min(10, len(main._dataset_order))]}")


    logger.info(f"Starting training. Total file processing events to run: {total_file_processing_events}. Resuming from: {cfg.current_epoch}.")
    logger.info(f"Files per corpus pass cycle: {num_files_per_corpus_pass}. Corpus repeats: {cfg.corpus_repeats}.")
    logger.info(f"Total unique dataset files available: {cfg.num_dataset_files}.")

    for global_file_event_idx in range(cfg.current_epoch, total_file_processing_events):
        epoch_rng, rng = jax.random.split(rng) # New RNG for each file event

        current_corpus_pass_num = global_file_event_idx // num_files_per_corpus_pass
        file_iter_in_corpus_pass = global_file_event_idx % num_files_per_corpus_pass
        
        dataset_file_pool_idx = main._dataset_order[file_iter_in_corpus_pass % cfg.num_dataset_files]
        
        train_file = f"{cfg.train_file_prefix}{dataset_file_pool_idx + 1}.csv.gz"
        logger.info(f"--- Corpus Pass {current_corpus_pass_num + 1}/{cfg.corpus_repeats} | File Iter {file_iter_in_corpus_pass + 1}/{num_files_per_corpus_pass} (Global Event {global_file_event_idx}) ---")
        logger.info(f"Loading training file: {train_file} (Original index: {dataset_file_pool_idx +1})")
        
        try:
            train_df_raw = pd.read_csv(train_file)
        except FileNotFoundError:
            logger.error(f"Training file {train_file} not found. Skipping this file event {global_file_event_idx}.")
            continue
        
        train_df = train_df_raw[['prompt', 'correct_answer']].copy()
        train_df['prompt'] = train_df['prompt'].fillna('').astype(str).apply(data_processor.normalize_string_content)
        train_df['correct_answer'] = train_df['correct_answer'].fillna('').astype(str).apply(data_processor.normalize_string_content)
        train_df = train_df.dropna().reset_index(drop=True)
        
        if cfg.get('non_arc_data_percentage', 0.0) > 0 or cfg.get('non_arc_data_percentage', 0.0) == 0.0:
            logger.info("Applying ARC/Non-ARC data processing...")
            is_arc_series = train_df['prompt'].str.startswith("solve: ")
            
            arc_df_candidates = train_df[is_arc_series]
            non_arc_df_initial = train_df[~is_arc_series]

            valid_arc_indices = [
                idx for idx, row in arc_df_candidates.iterrows() 
                if DataProcessor.filter_arc_data_item(row['prompt'], row['correct_answer'])
            ]
            arc_df_final = arc_df_candidates.loc[valid_arc_indices]
            
            num_arc_samples = len(arc_df_final)
            logger.info(f"Valid ARC samples after filtering: {num_arc_samples}")
            
            target_non_arc_percentage = cfg.non_arc_data_percentage
            available_non_arc_count = len(non_arc_df_initial)
            num_non_arc_to_sample = 0

            if available_non_arc_count == 0 or target_non_arc_percentage == 0.0:
                num_non_arc_to_sample = 0
            elif target_non_arc_percentage == 1.0:
                num_non_arc_to_sample = available_non_arc_count
            else:
                if num_arc_samples == 0:
                     num_non_arc_to_sample = available_non_arc_count if target_non_arc_percentage > 0 else 0
                else:
                    ideal_non_arc_float = (num_arc_samples * target_non_arc_percentage) / (1.0 - target_non_arc_percentage)
                    calculated_target_non_arc_count = math.ceil(ideal_non_arc_float)
                    num_non_arc_to_sample = int(min(calculated_target_non_arc_count, available_non_arc_count))
                    num_non_arc_to_sample = max(0, num_non_arc_to_sample)
            
            if num_non_arc_to_sample > 0:
                non_arc_df_sampled = non_arc_df_initial.sample(n=num_non_arc_to_sample, random_state=cfg.seed + global_file_event_idx)
            else:
                non_arc_df_sampled = pd.DataFrame(columns=['prompt', 'correct_answer'])

            logger.info(f"Target non-ARC %: {target_non_arc_percentage*100:.2f}%. Available non-ARC: {available_non_arc_count}. Sampled non-ARC: {len(non_arc_df_sampled)}")
            
            train_df = pd.concat([arc_df_final, non_arc_df_sampled], ignore_index=True)
            train_df = train_df.sample(frac=1, random_state=cfg.seed + global_file_event_idx).reset_index(drop=True)
            logger.info(f"Total samples after ARC/Non-ARC processing: {len(train_df)}")

        extra_dfs = load_extra_datasets(cfg, len(train_df), data_processor)
        if extra_dfs:
            train_df = pd.concat([train_df] + extra_dfs, ignore_index=True).dropna()
            train_df = train_df.sample(frac=1, random_state=cfg.seed + global_file_event_idx + 1).reset_index(drop=True)
        
        logger.info(f"Dataset size before augmentations: {len(train_df)}")
        train_df = data_processor.apply_char_answer_reversal(train_df)
        train_df = data_processor.apply_multi_answer_augmentation(train_df)
        train_df = data_processor.apply_span_masking(train_df)
        train_df = data_processor.apply_word_reversals(train_df)
        train_df = data_processor.apply_span_corruption(train_df)
        train_df = train_df.dropna().reset_index(drop=True)
        logger.info(f"Dataset size after augmentations: {len(train_df)}")
        
        if cfg.max_train_samples and len(train_df) > cfg.max_train_samples:
            logger.info(f"Sampling down to max_train_samples: {cfg.max_train_samples}")
            train_df = train_df.sample(n=cfg.max_train_samples, random_state=cfg.seed + global_file_event_idx)
        
        if len(train_df) == 0:
            logger.warning(f"No training data after processing for file event {global_file_event_idx}. Skipping.")
            continue

        train_dataset = Dataset.from_pandas(train_df)
        del train_df
        train_dataset = train_dataset.map(
            data_processor.preprocess_function, batched=True,
            remove_columns=train_dataset.column_names, num_proc=cfg.preprocessing_num_workers,
            desc=f"Tokenizing Data for File Event {global_file_event_idx}"
        )
        
        current_lr_fn_for_epoch = _initial_lr_fn_for_state
        if cfg.reset_lr_each_epoch:
            current_lr_fn_for_epoch = create_learning_rate_schedule(
                len(train_dataset), global_train_batch_size, 1,
                cfg.warmup_steps, cfg.learning_rate, reset_each_epoch=True
            )

        swp_instance = None
        if cfg.use_swp:
            swp_instance = StochasticWeightPerturbation(cfg)

        p_train_step_fn = partial(train_step, config=cfg, learning_rate_fn=current_lr_fn_for_epoch, swp=swp_instance)
        
        p_train_step = jax.pmap(p_train_step_fn, axis_name="batch", donate_argnums=(0,))
        
        steps_per_file_epoch = len(train_dataset) // global_train_batch_size
        if steps_per_file_epoch == 0:
            logger.warning(f"Dataset for file event {global_file_event_idx} too small for one batch ({len(train_dataset)} samples, global_batch_size {global_train_batch_size}). Skipping training for this file.")
            continue
            
        train_loader_rng, epoch_rng = jax.random.split(epoch_rng)
        train_loader = data_loader(
            train_loader_rng, train_dataset, global_train_batch_size, 
            shuffle=cfg.shuffle_training_data, drop_last=True 
        )
        
        for step_in_file_epoch in tqdm(range(steps_per_file_epoch), 
                                 desc=f"File Event {global_file_event_idx} (Corpus {current_corpus_pass_num+1}, FileIter {file_iter_in_corpus_pass+1})", 
                                 position=0, leave=True, disable=jax.process_index() != 0):
            try: 
                batch = next(train_loader)
            except StopIteration:
                logger.warning(f"Train loader exhausted prematurely at step {step_in_file_epoch}/{steps_per_file_epoch} for file event {global_file_event_idx}."); break
            
            batch = shard(batch)
            
            state, metrics = p_train_step(state, batch)
            
            if jax.process_index() == 0:
                current_global_step = int(jax.device_get(state.step[0]))
                if current_global_step > 0 and current_global_step % cfg.logging_steps == 0:
                    metrics_host = jax.device_get(jax.tree_map(lambda x: x[0], metrics))
                    logger.info(f"File Event {global_file_event_idx}, Step in File {step_in_file_epoch}/{steps_per_file_epoch}, Global Step {current_global_step}: loss={metrics_host['loss']:.4f}, lr={metrics_host['learning_rate']:.6e}")
            
                if current_global_step > 0 and current_global_step % cfg.save_steps == 0:
                    save_checkpoint(model, tokenizer, state, cfg.output_dir, global_file_event_idx, current_global_step)
        
        if jax.process_index() == 0:
            final_global_step_for_file = int(jax.device_get(state.step[0]))
            save_checkpoint(model, tokenizer, state, cfg.output_dir, global_file_event_idx, final_global_step_for_file)
            output_path = Path(cfg.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            with open(output_path / "last_completed_file_event.txt", "w") as f:
                f.write(str(global_file_event_idx))
            logger.info(f"Completed file event {global_file_event_idx}. Checkpoint and progress saved. Global step: {final_global_step_for_file}")

    logger.info("Training completed.")

if __name__ == "__main__":
    main()

### Example Configuration: training_config.yaml ###
# To be placed in the same directory as the script.
#
# # Configuration for LT5 Large model training - Updated for new script
#
# # Model configuration
# model_name_or_path: "./"
# config_name: null
# tokenizer_name: null
# cache_dir: null
# use_fast_tokenizer: true
# dtype: "bfloat16" # Set to "bfloat16" for TPUs, "float32" for GPUs without bfloat16 support
# use_auth_token: false
# pad_token_id: null
# decoder_start_token_id: null
#
# # Tokenizer Dropout configuration
# tokenizer_dropout:
#   enabled: true
#   rate: 0.1 # Probability for BPE dropout.
#
# # Data configuration
# train_file_prefix: "../testing_datasets/train_sample_1000_items_" # For testing
# num_dataset_files: 1 # For testing
# max_source_length: 3400
# max_target_length: 1800
# max_train_samples: 600000
# preprocessing_num_workers: 1
# overwrite_cache: false
#
# # Training configuration
# output_dir: "./"
# overwrite_output_dir: true
# per_device_train_batch_size: 3
# learning_rate: 4e-6
# reset_lr_each_epoch: true
# num_epochs: 164
# corpus_repeats: 1
# current_epoch: 0 # This is the starting file event index
# warmup_steps: 0
# logging_steps: 100
# save_steps: 500
# seed: 42
# gradient_checkpointing: true
# shuffle_training_data: true
# label_smoothing_factor: 0.1
# random_dataset_order: true
# non_arc_data_percentage: 0.25
#
# # Optimizer configuration
# weight_decay: 0.01
# adam_beta1: 0.9
# adam_beta2: 0.999
# adam_epsilon: 1e-8
#
# # Stochastic Weight Perturbation (SWP)
# use_swp: false
# # SWP parameters are now nested under their own block
# swp:
#   steps: 100 # Apply SWP on average every 100 steps
#   ratio: 0.005 # Perturbation strength
#   tensor_perturb_prob: 0.1 # Perturb only 10% of tensors when SWP is applied
#   partition_model: true # Recommended for multi-host training
#
# # Gated Phase Transition (GAPT) - Not implemented in this script
# gapt:
#   enabled: false
#   mbe_weight: 0.01
#   mbe_alpha: 2.0
#   layers_to_regularize: [6, 7, 8, 9, 10, 11, 12, 13, 14]
#   patience_mem: 200
#   patience_comp: 200
#   delta_threshold: 0.001
#   tau_threshold: 0.05
#
# # Augmentation Configuration
# char_answer_reversal_enabled: true
# char_answer_reversal_fraction: 0.1
# word_prompt_reversal_fraction: 0.05
# word_answer_reversal_fraction: 0.05
# word_both_reversal_fraction: 0.05
# apply_span_masking: true
# span_masking_apply_percentage: 0.05
# span_masking_augmentation_count: 10
# span_masking_min_percent: 0.01
# span_masking_max_percent: 0.15
# span_masking_include_answer_percent: 0.4
# span_masking_preprompt_length: 0
# sequential_parts_split: 0
#
# # Layer Dropout
# layer_dropout_rate: 0.2 # Probability of dropping a layer during training. 0.0 to disable.
# layer_dropout_exclude_layers: [] # List of layer indices to exclude. e.g., [0, -1] for first and last.
#
# # Span Corruption
# span_corruption_probability: 0.15
# span_corruption_mean_length: 3
# span_corruption_augmentation_probability: 0.1
#
# # Multi-Answer Augmentation
# multi_answer_aug_percent: 0.1 # Apply to 10% of ARC-like data
# multi_answer_max_answers: 3   # Generate up to 3 augmented answers per item
#
# # Extra datasets
# extra_datasets: []
#
# # Hydra configuration
# hydra:
#   run:
#     dir: ./outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}
#   job_logging:
#     formatters:
#       simple:
#         format: '[%(asctime)s][%(name)s][%(levelname)s] - %(message)s'