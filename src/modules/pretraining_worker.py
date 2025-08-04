"""
Pre-training worker module for ARC Prize 2025 solution
Imports augmentation methods from flax_pod_trainer_hydra.py and integrates with distributed system
Supports both GPU (PyTorch) and TPU (JAX/Flax) training
"""

import os
import sys
import time
import logging
import traceback
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np

# Import configuration
from .config import *

# Import existing data processing utilities
from .grid_utils import format_grid_display
from .utils import setup_multiprocessing

# Import augmentation methods from flax_pod_trainer_hydra.py
try:
    # Add the src directory to path to import flax_pod_trainer_hydra
    src_dir = Path(__file__).parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    
    from flax_pod_trainer_hydra import (
        DataProcessor,
        StochasticWeightPerturbation,
        TrainState,
        create_learning_rate_schedule,
        create_train_state,
        train_step,
        save_checkpoint,
        data_loader,
        load_extra_datasets,
        shift_tokens_right,
        main as flax_main
    )
    FLAX_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import flax_pod_trainer_hydra: {e}")
    FLAX_AVAILABLE = False

# Conditional imports based on TPU usage
if USE_TPU:
    try:
        import jax
        import jax.numpy as jnp
        import optax
        from flax import jax_utils
        from flax.training.common_utils import shard
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            FlaxAutoModelForSeq2SeqLM,
            FlaxAutoModelForCausalLM,
        )
        from datasets import Dataset
        JAX_AVAILABLE = True
    except ImportError as e:
        print(f"Warning: JAX/Flax imports failed for TPU mode: {e}")
        JAX_AVAILABLE = False
        USE_TPU = False
else:
    try:
        import torch
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            AutoModelForSeq2SeqLM,
            AutoModelForCausalLM,
            TrainingArguments,
            Trainer,
            DataCollatorForSeq2Seq,
            DataCollatorForLanguageModeling,
        )
        from datasets import Dataset
        TORCH_AVAILABLE = True
    except ImportError as e:
        print(f"Warning: PyTorch imports failed for GPU mode: {e}")
        TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

class PretrainingDataProcessor:
    """
    Data processor for pre-training that uses augmentation methods from flax_pod_trainer_hydra.py
    """
    
    def __init__(self, tokenizer, config: Dict[str, Any]):
        self.tokenizer = tokenizer
        self.config = config
        
        # Initialize the flax data processor if available
        if FLAX_AVAILABLE:
            # Convert our config dict to the format expected by flax processor
            self.flax_processor = DataProcessor(tokenizer, self._convert_config_to_omegaconf())
        else:
            self.flax_processor = None
            print("Warning: Flax data processor not available, using simplified augmentations")
    
    def _convert_config_to_omegaconf(self):
        """Convert our config dict to OmegaConf-like object for flax processor"""
        from collections import namedtuple
        
        # Create a simple namespace object that mimics OmegaConf behavior
        ConfigNamespace = namedtuple('ConfigNamespace', ['get'])
        
        class SimpleConfig:
            def __init__(self, data):
                self._data = data
            
            def get(self, key, default=None):
                return self._data.get(key, default)
            
            def __getattr__(self, key):
                return self._data.get(key)
        
        return SimpleConfig(self.config)
    
    def process_pretraining_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all augmentations from flax_pod_trainer_hydra.py to the input DataFrame
        """
        if self.flax_processor is None:
            print("Warning: Using simplified augmentations due to missing flax processor")
            return self._apply_simplified_augmentations(df)
        
        print(f"Starting pre-training data processing with {len(df)} samples")
        
        # Apply augmentations in the same order as flax_pod_trainer_hydra.py
        try:
            # Character answer reversal
            df = self.flax_processor.apply_char_answer_reversal(df)
            print(f"After character answer reversal: {len(df)} samples")
            
            # Multi-answer augmentation
            df = self.flax_processor.apply_multi_answer_augmentation(df)
            print(f"After multi-answer augmentation: {len(df)} samples")
            
            # Span masking
            df = self.flax_processor.apply_span_masking(df)
            print(f"After span masking: {len(df)} samples")
            
            # Word reversals
            df = self.flax_processor.apply_word_reversals(df)
            print(f"After word reversals: {len(df)} samples")
            
            # Span corruption
            df = self.flax_processor.apply_span_corruption(df)
            print(f"After span corruption: {len(df)} samples")
            
            # Clean up any NaN values
            df = df.dropna().reset_index(drop=True)
            print(f"Final processed samples: {len(df)}")
            
        except Exception as e:
            print(f"Error during augmentation processing: {e}")
            traceback.print_exc()
            # Fall back to simplified processing
            df = self._apply_simplified_augmentations(df)
        
        return df
    
    def _apply_simplified_augmentations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Simplified augmentations when flax processor is not available
        """
        print("Applying simplified augmentations...")
        
        augmented_rows = []
        
        for _, row in df.iterrows():
            # Original row
            augmented_rows.append(row.to_dict())
            
            # Simple character reversal with small probability
            if np.random.random() < 0.1:  # 10% chance
                new_row = row.copy()
                new_row['prompt'] = f"reversed: {row['prompt']}"
                new_row['correct_answer'] = row['correct_answer'][::-1]
                augmented_rows.append(new_row.to_dict())
            
            # Simple word reversal with small probability
            if np.random.random() < 0.05:  # 5% chance
                words = row['prompt'].split()
                new_row = row.copy()
                new_row['prompt'] = f"words reversed: {' '.join(words[::-1])}"
                new_row['correct_answer'] = row['correct_answer']
                augmented_rows.append(new_row.to_dict())
        
        augmented_df = pd.DataFrame(augmented_rows)
        print(f"Simplified augmentation: {len(df)} -> {len(augmented_df)} samples")
        return augmented_df
    
    def preprocess_for_training(self, df: pd.DataFrame) -> Dataset:
        """
        Convert DataFrame to HuggingFace Dataset format for training
        """
        # Convert to dataset
        dataset = Dataset.from_pandas(df)
        
        # Tokenize the data
        def tokenize_function(examples):
            if USE_TPU and self.flax_processor:
                # Use flax processor's tokenization
                return self.flax_processor.preprocess_function(examples)
            else:
                # Standard PyTorch tokenization
                model_inputs = self.tokenizer(
                    examples["prompt"],
                    max_length=self.config.get('max_source_length', 2048),
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt" if not USE_TPU else "np"
                )
                
                labels = self.tokenizer(
                    text_target=examples["correct_answer"],
                    max_length=self.config.get('max_target_length', 512),
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt" if not USE_TPU else "np"
                )
                
                model_inputs["labels"] = labels["input_ids"]
                return model_inputs
        
        # Apply tokenization
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Tokenizing pre-training data"
        )
        
        return tokenized_dataset

class PretrainingExecutor:
    """
    Handles pre-training execution for both GPU and TPU modes
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device_type = "TPU" if USE_TPU else "GPU"
        
        print(f"Initializing PretrainingExecutor for {self.device_type} training")
        
        # Setup multiprocessing
        setup_multiprocessing()
        
        # Initialize logging
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=logging.INFO
        )
    
    def run_pretraining(
        self,
        dataset_files: List[str],
        model_path: str,
        output_dir: str,
        training_args: Dict[str, Any]
    ) -> bool:
        """
        Main pre-training execution function
        
        Args:
            dataset_files: List of dataset file paths to use for pre-training
            model_path: Path to base model to pre-train
            output_dir: Directory to save pre-trained model
            training_args: Training configuration arguments
            
        Returns:
            bool: True if pre-training succeeded, False otherwise
        """
        try:
            print(f"Starting pre-training with {len(dataset_files)} dataset files")
            print(f"Model: {model_path}")
            print(f"Output: {output_dir}")
            print(f"Device: {self.device_type}")
            
            # Load and process data
            processed_dataset = self._load_and_process_data(dataset_files, model_path)
            
            if len(processed_dataset) == 0:
                print("No data loaded for pre-training")
                return False
            
            print(f"Loaded {len(processed_dataset)} training samples")
            
            # Run training based on device type
            if USE_TPU and JAX_AVAILABLE and FLAX_AVAILABLE:
                success = self._run_tpu_training(
                    processed_dataset, model_path, output_dir, training_args
                )
            elif TORCH_AVAILABLE:
                success = self._run_gpu_training(
                    processed_dataset, model_path, output_dir, training_args
                )
            else:
                print("Error: No suitable training backend available")
                return False
            
            if success:
                print(f"Pre-training completed successfully. Model saved to: {output_dir}")
            else:
                print("Pre-training failed")
            
            return success
            
        except Exception as e:
            print(f"Pre-training failed with exception: {e}")
            traceback.print_exc()
            return False
    
    def _load_and_process_data(self, dataset_files: List[str], model_path: str) -> Dataset:
        """
        Load and process training data from multiple files
        """
        # Load tokenizer with optional dropout
        sp_model_kwargs = {}
        tokenizer_dropout_config = self.config.get('tokenizer_dropout', {})
        if tokenizer_dropout_config.get('enabled', False) and tokenizer_dropout_config.get('rate', 0.0) > 0.0:
            sp_model_kwargs = {"enable_sampling": True, "alpha": tokenizer_dropout_config['rate']}
            print(f"Tokenizer BPE dropout enabled with rate (alpha): {tokenizer_dropout_config['rate']}. Passing sp_model_kwargs: {sp_model_kwargs}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_path, **(sp_model_kwargs if sp_model_kwargs else {}))
        
        # Initialize data processor
        processor = PretrainingDataProcessor(tokenizer, self.config)
        
        # Load all data files
        all_dataframes = []
        
        for file_path in dataset_files:
            if not os.path.exists(file_path):
                print(f"Warning: Dataset file not found: {file_path}")
                continue
            
            try:
                print(f"Loading dataset file: {file_path}")
                
                if file_path.endswith('.csv.gz') or file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                elif file_path.endswith('.parquet'):
                    df = pd.read_parquet(file_path)
                else:
                    print(f"Warning: Unsupported file format: {file_path}")
                    continue
                
                # Ensure required columns exist
                if 'prompt' not in df.columns or 'correct_answer' not in df.columns:
                    print(f"Warning: Required columns missing in {file_path}")
                    continue
                
                # Select only required columns
                df = df[['prompt', 'correct_answer']].copy()
                
                # Clean data
                df['prompt'] = df['prompt'].fillna('').astype(str)
                df['correct_answer'] = df['correct_answer'].fillna('').astype(str)
                df = df.dropna().reset_index(drop=True)
                
                if len(df) > 0:
                    all_dataframes.append(df)
                    print(f"Loaded {len(df)} samples from {file_path}")
                else:
                    print(f"Warning: No valid samples in {file_path}")
                    
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
        
        if not all_dataframes:
            print("Error: No valid datasets loaded")
            return Dataset.from_dict({"prompt": [], "correct_answer": []})
        
        # Combine all dataframes
        combined_df = pd.concat(all_dataframes, ignore_index=True)
        print(f"Combined dataset size before processing: {len(combined_df)}")
        
        # Apply augmentations
        processed_df = processor.process_pretraining_data(combined_df)
        
        # Limit dataset size if specified
        max_samples = self.config.get('max_pretraining_samples')
        if max_samples and len(processed_df) > max_samples:
            processed_df = processed_df.sample(n=max_samples, random_state=42).reset_index(drop=True)
            print(f"Sampled down to {max_samples} samples")
        
        # Convert to HuggingFace Dataset
        dataset = processor.preprocess_for_training(processed_df)
        
        return dataset
    
    def _run_gpu_training(
        self,
        dataset: Dataset,
        model_path: str,
        output_dir: str,
        training_args: Dict[str, Any]
    ) -> bool:
        """
        Run pre-training using PyTorch on GPU(s)
        """
        try:
            print("Starting GPU-based pre-training with PyTorch")
            
            # Check model type from config
            model_type = self.config.get('model_type', 'seq2seq')
            is_causal_lm = self.config.get('is_causal_lm', False)
            
            print(f"Model type: {model_type}, Is causal LM: {is_causal_lm}")
            
            # Load model and tokenizer with optional dropout
            sp_model_kwargs = {}
            tokenizer_dropout_config = self.config.get('tokenizer_dropout', {})
            if tokenizer_dropout_config.get('enabled', False) and tokenizer_dropout_config.get('rate', 0.0) > 0.0:
                sp_model_kwargs = {"enable_sampling": True, "alpha": tokenizer_dropout_config['rate']}
                print(f"Tokenizer BPE dropout enabled with rate (alpha): {tokenizer_dropout_config['rate']}. Passing sp_model_kwargs: {sp_model_kwargs}")
            
            tokenizer = AutoTokenizer.from_pretrained(model_path, **(sp_model_kwargs if sp_model_kwargs else {}))
            
            if is_causal_lm or model_type == 'causal_lm':
                model = AutoModelForCausalLM.from_pretrained(model_path)
                print("Loaded causal LM model for pre-training")
                
                # Fix padding token for causal LM models
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                    print(f"Set pad_token to eos_token for causal LM: {tokenizer.pad_token}")
            else:
                model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
                print("Loaded seq2seq model for pre-training")
            
            print(f"Tokenizer pad token ID: {tokenizer.pad_token_id}")
            print(f"Tokenizer EOS token ID: {tokenizer.eos_token_id}")
            
            # Choose appropriate data collator
            if is_causal_lm or model_type == 'causal_lm':
                data_collator = DataCollatorForLanguageModeling(
                    tokenizer=tokenizer,
                    mlm=False,  # Causal LM doesn't use masked language modeling
                    return_tensors="pt"
                )
            else:
                data_collator = DataCollatorForSeq2Seq(
                    tokenizer=tokenizer,
                    model=model,
                    padding=True,
                    return_tensors="pt"
                )
            
            # Set up training arguments
            training_arguments = TrainingArguments(
                output_dir=output_dir,
                overwrite_output_dir=True,
                do_train=True,
                do_eval=False,
                per_device_train_batch_size=training_args.get('per_device_train_batch_size', 1),
                gradient_accumulation_steps=training_args.get('gradient_accumulation_steps', 16),
                learning_rate=training_args.get('learning_rate', 5e-5),
                weight_decay=training_args.get('weight_decay', 0.01),
                num_train_epochs=training_args.get('num_train_epochs', 1),
                warmup_ratio=training_args.get('warmup_ratio', 0.1),
                logging_steps=training_args.get('logging_steps', 100),
                save_steps=training_args.get('save_steps', 1000),
                save_total_limit=training_args.get('save_total_limit', 2),
                dataloader_num_workers=training_args.get('dataloader_num_workers', 0),
                fp16=training_args.get('use_fp16', False),
                bf16=training_args.get('use_bf16', False),
                gradient_checkpointing=training_args.get('use_gradient_checkpointing', False),
                remove_unused_columns=False,
                report_to=None,  # Disable wandb/tensorboard
                seed=training_args.get('seed', 42),
            )
            
            # For gradient noise, we'll need a custom trainer
            if training_args.get('add_gradient_noise', False):
                class GradientNoiseTrainer(Trainer):
                    def __init__(self, gradient_noise_scale=0.001, **kwargs):
                        super().__init__(**kwargs)
                        self.gradient_noise_scale = gradient_noise_scale
                    
                    def training_step(self, model, inputs, num_items_in_batch=None):
                        """Training step with gradient noise."""
                        model.train()
                        inputs = self._prepare_inputs(inputs)
                        
                        with self.compute_loss_context_manager():
                            loss = self.compute_loss(model, inputs)
                            
                        if self.args.n_gpu > 1:
                            loss = loss.mean()
                            
                        if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
                            loss = loss / self.args.gradient_accumulation_steps
                            
                        self.accelerator.backward(loss)
                        
                        # Add gradient noise
                        if self.gradient_noise_scale > 0:
                            for param in model.parameters():
                                if param.grad is not None:
                                    noise = torch.randn_like(param.grad) * self.gradient_noise_scale
                                    param.grad.add_(noise)
                                    
                        return loss.detach() / self.args.gradient_accumulation_steps
                
                # Initialize trainer with gradient noise
                trainer = GradientNoiseTrainer(
                    model=model,
                    args=training_arguments,
                    train_dataset=dataset,
                    tokenizer=tokenizer,
                    data_collator=data_collator,
                    gradient_noise_scale=training_args.get('gradient_noise_scale', 0.001),
                )
            else:
                # Initialize standard trainer
                trainer = Trainer(
                    model=model,
                    args=training_arguments,
                    train_dataset=dataset,
                    tokenizer=tokenizer,
                    data_collator=data_collator,
                )
            
            # Start training
            print(f"Starting training with {len(dataset)} samples...")
            trainer.train()
            
            # Save final model
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)
            
            print("GPU pre-training completed successfully")
            return True
            
        except Exception as e:
            print(f"GPU pre-training failed: {e}")
            traceback.print_exc()
            return False
    
    def _run_tpu_training(
        self,
        dataset: Dataset,
        model_path: str,
        output_dir: str,
        training_args: Dict[str, Any]
    ) -> bool:
        """
        Run pre-training using JAX/Flax on TPU
        """
        try:
            print("Starting TPU-based pre-training with JAX/Flax")
            
            if not FLAX_AVAILABLE:
                print("Error: Flax training components not available")
                return False
            
            # Set up JAX for TPU
            print(f"JAX process: {jax.process_index()} / {jax.process_count()}")
            print(f"JAX devices: {jax.device_count()}, Local devices: {jax.local_device_count()}")
            
            # Check model type from config
            model_type = self.config.get('model_type', 'seq2seq')
            is_causal_lm = self.config.get('is_causal_lm', False)
            
            print(f"TPU Model type: {model_type}, Is causal LM: {is_causal_lm}")
            
            # Load model and tokenizer with optional dropout
            sp_model_kwargs = {}
            tokenizer_dropout_config = self.config.get('tokenizer_dropout', {})
            if tokenizer_dropout_config.get('enabled', False) and tokenizer_dropout_config.get('rate', 0.0) > 0.0:
                sp_model_kwargs = {"enable_sampling": True, "alpha": tokenizer_dropout_config['rate']}
                print(f"Tokenizer BPE dropout enabled with rate (alpha): {tokenizer_dropout_config['rate']}. Passing sp_model_kwargs: {sp_model_kwargs}")
            
            tokenizer = AutoTokenizer.from_pretrained(model_path, **(sp_model_kwargs if sp_model_kwargs else {}))
            config = AutoConfig.from_pretrained(model_path)
            
            if is_causal_lm or model_type == 'causal_lm':
                model = FlaxAutoModelForCausalLM.from_pretrained(
                    model_path,
                    config=config,
                    seed=training_args.get('seed', 42),
                    dtype=jnp.bfloat16 if training_args.get('use_bf16', False) else jnp.float32
                )
                print("Loaded causal LM model for TPU pre-training")
                
                # Fix padding token for causal LM models
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                    print(f"Set pad_token to eos_token for causal LM: {tokenizer.pad_token}")
            else:
                model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
                    model_path,
                    config=config,
                    seed=training_args.get('seed', 42),
                dtype=jnp.bfloat16 if training_args.get('use_bf16', False) else jnp.float32
            )
            
            print(f"TPU Tokenizer pad token ID: {tokenizer.pad_token_id}")
            print(f"TPU Tokenizer EOS token ID: {tokenizer.eos_token_id}")
            
            # Set up training configuration (convert to OmegaConf-like format)
            flax_config = self._create_flax_config(training_args, tokenizer)
            
            # Create learning rate schedule
            global_batch_size = (
                training_args.get('per_device_train_batch_size', 1) * 
                jax.device_count()
            )
            
            learning_rate_fn = create_learning_rate_schedule(
                train_ds_size=len(dataset),
                train_batch_size=global_batch_size,
                num_epochs=training_args.get('num_train_epochs', 1),
                warmup_steps=training_args.get('warmup_steps', 0),
                learning_rate=training_args.get('learning_rate', 5e-5),
                reset_each_epoch=False
            )
            
            # Create training state
            rng = jax.random.PRNGKey(training_args.get('seed', 42))
            rng, dropout_rng = jax.random.split(rng)
            
            state = create_train_state(model, learning_rate_fn, flax_config, dropout_rng)
            state = state.replicate()
            
            # Set up data loader
            steps_per_epoch = len(dataset) // global_batch_size
            if steps_per_epoch == 0:
                print("Error: Dataset too small for batch size")
                return False
            
            # Initialize SWP if enabled
            swp_instance = None
            if flax_config.get('use_swp', False):
                swp_instance = StochasticWeightPerturbation(flax_config)
            
            # Create training step function
            from functools import partial
            p_train_step_fn = partial(
                train_step,
                config=flax_config,
                learning_rate_fn=learning_rate_fn,
                swp=swp_instance
            )
            p_train_step = jax.pmap(p_train_step_fn, axis_name="batch", donate_argnums=(0,))
            
            # Training loop
            num_epochs = training_args.get('num_train_epochs', 1)
            logging_steps = training_args.get('logging_steps', 100)
            save_steps = training_args.get('save_steps', 1000)
            
            print(f"Starting TPU training: {num_epochs} epochs, {steps_per_epoch} steps per epoch")
            
            for epoch in range(num_epochs):
                print(f"Epoch {epoch + 1}/{num_epochs}")
                
                # Create data loader for this epoch
                train_loader_rng, rng = jax.random.split(rng)
                train_loader = data_loader(
                    train_loader_rng,
                    dataset,
                    global_batch_size,
                    shuffle=True,
                    drop_last=True
                )
                
                epoch_start_time = time.time()
                
                for step in range(steps_per_epoch):
                    try:
                        batch = next(train_loader)
                    except StopIteration:
                        print(f"Data loader exhausted at step {step}")
                        break
                    
                    # Shard batch across devices
                    batch = shard(batch)
                    
                    # Training step
                    state, metrics = p_train_step(state, batch)
                    
                    # Logging
                    if jax.process_index() == 0:
                        current_step = int(jax.device_get(state.step[0]))
                        
                        if current_step % logging_steps == 0:
                            metrics_host = jax.device_get(jax.tree_map(lambda x: x[0], metrics))
                            print(f"Epoch {epoch + 1}, Step {step}, Global Step {current_step}: "
                                  f"loss={metrics_host['loss']:.4f}, "
                                  f"lr={metrics_host['learning_rate']:.6e}")
                        
                        # Save checkpoint
                        if current_step % save_steps == 0:
                            save_checkpoint(model, tokenizer, state, output_dir, epoch, current_step)
                
                epoch_time = time.time() - epoch_start_time
                print(f"Epoch {epoch + 1} completed in {epoch_time:.1f}s")
            
            # Save final model
            if jax.process_index() == 0:
                final_step = int(jax.device_get(state.step[0]))
                save_checkpoint(model, tokenizer, state, output_dir, num_epochs, final_step)
            
            print("TPU pre-training completed successfully")
            return True
            
        except Exception as e:
            print(f"TPU pre-training failed: {e}")
            traceback.print_exc()
            return False
    
    def _create_flax_config(self, training_args: Dict[str, Any], tokenizer) -> Dict[str, Any]:
        """
        Create configuration object compatible with flax training functions
        """
        config = {
            # Model configuration
            'max_source_length': training_args.get('max_input_length', 2048),
            'max_target_length': training_args.get('max_target_length', 512),
            'pad_token_id': tokenizer.pad_token_id,
            'decoder_start_token_id': tokenizer.bos_token_id or tokenizer.pad_token_id,
            
            # Training configuration
            'per_device_train_batch_size': training_args.get('per_device_train_batch_size', 1),
            'learning_rate': training_args.get('learning_rate', 5e-5),
            'weight_decay': training_args.get('weight_decay', 0.01),
            'adam_beta1': training_args.get('adam_beta1', 0.9),
            'adam_beta2': training_args.get('adam_beta2', 0.999),
            'adam_epsilon': training_args.get('adam_epsilon', 1e-8),
            'label_smoothing_factor': training_args.get('label_smoothing_factor', 0.1),
            'gradient_checkpointing': training_args.get('use_gradient_checkpointing', False),
            
            # SWP configuration
            'use_swp': training_args.get('use_swp', False),
            'swp_steps': training_args.get('swp_steps', 100),
            'swp_ratio': training_args.get('swp_ratio', 0.005),
            'swp_tensor_perturb_prob': training_args.get('swp_tensor_perturb_prob', 0.1),
            
            # Gradient noise settings
            'add_gradient_noise': training_args.get('add_gradient_noise', False),
            'gradient_noise_scale': training_args.get('gradient_noise_scale', 0.001),
            
            # Layer dropout
            'layer_dropout_rate': training_args.get('layer_dropout_rate', 0.0),
            'layer_dropout_exclude_layers': training_args.get('layer_dropout_exclude_layers', []),
            
            # Augmentation configuration (for data processor)
            'char_answer_reversal_enabled': self.config.get('char_answer_reversal_enabled', True),
            'char_answer_reversal_fraction': self.config.get('char_answer_reversal_fraction', 0.1),
            'multi_answer_aug_percent': self.config.get('multi_answer_aug_percent', 0.1),
            'multi_answer_max_answers': self.config.get('multi_answer_max_answers', 3),
            'apply_span_masking': self.config.get('apply_span_masking', True),
            'span_masking_apply_percentage': self.config.get('span_masking_apply_percentage', 0.05),
            'span_masking_augmentation_count': self.config.get('span_masking_augmentation_count', 10),
            'span_masking_min_percent': self.config.get('span_masking_min_percent', 0.01),
            'span_masking_max_percent': self.config.get('span_masking_max_percent', 0.15),
            'span_masking_include_answer_percent': self.config.get('span_masking_include_answer_percent', 0.4),
            'span_masking_preprompt_length': self.config.get('span_masking_preprompt_length', 0),
            'sequential_parts_split': self.config.get('sequential_parts_split', 0),
            'word_prompt_reversal_fraction': self.config.get('word_prompt_reversal_fraction', 0.05),
            'word_answer_reversal_fraction': self.config.get('word_answer_reversal_fraction', 0.05),
            'word_both_reversal_fraction': self.config.get('word_both_reversal_fraction', 0.05),
            'span_corruption_probability': self.config.get('span_corruption_probability', 0.15),
            'span_corruption_mean_length': self.config.get('span_corruption_mean_length', 3),
            'span_corruption_augmentation_probability': self.config.get('span_corruption_augmentation_probability', 0.1),
        }
        
        # Create a simple namespace object that has a get method
        class ConfigNamespace:
            def __init__(self, data):
                self._data = data
                # Set attributes for direct access
                for key, value in data.items():
                    setattr(self, key, value)
            
            def get(self, key, default=None):
                return self._data.get(key, default)
        
        return ConfigNamespace(config)

def run_pretraining_distributed(
    dataset_files: List[str],
    model_path: str,
    output_dir: str,
    config: Dict[str, Any]
) -> bool:
    """
    Main entry point for distributed pre-training
    
    Args:
        dataset_files: List of dataset file paths for pre-training
        model_path: Path to base model
        output_dir: Output directory for trained model
        config: Configuration dictionary
        
    Returns:
        bool: True if pre-training succeeded
    """
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract training arguments from config
        training_args = config.get('pretraining', {})
        
        # Initialize executor
        executor = PretrainingExecutor(config)
        
        # Run pre-training
        success = executor.run_pretraining(
            dataset_files, model_path, output_dir, training_args
        )
        
        return success
        
    except Exception as e:
        print(f"Distributed pre-training failed: {e}")
        traceback.print_exc()
        return False

# Example usage
if __name__ == "__main__":
    # Example configuration
    config = {
        'max_source_length': 2048,
        'max_target_length': 512,
        'max_pretraining_samples': 100000,
        'char_answer_reversal_enabled': True,
        'char_answer_reversal_fraction': 0.1,
        'multi_answer_aug_percent': 0.1,
        'multi_answer_max_answers': 3,
        'apply_span_masking': True,
        'span_masking_apply_percentage': 0.05,
        'pretraining': {
            'per_device_train_batch_size': 4,
            'gradient_accumulation_steps': 16,
            'learning_rate': 5e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'warmup_ratio': 0.1,
            'logging_steps': 100,
            'save_steps': 1000,
            'use_bf16': True,
            'use_gradient_checkpointing': True,
            'seed': 42,
        }
    }
    
    dataset_files = [
        "path/to/dataset1.csv.gz",
        "path/to/dataset2.csv.gz",
    ]
    
    success = run_pretraining_distributed(
        dataset_files=dataset_files,
        model_path="path/to/base/model",
        output_dir="path/to/output/model",
        config=config
    )
    
    print(f"Pre-training {'succeeded' if success else 'failed'}")