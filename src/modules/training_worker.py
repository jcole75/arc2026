# File: ./src/modules/training_worker.py

#!/usr/bin/env python3
"""Improved training worker script for distributed training with best practices."""

import os
import sys
import warnings
import torch
import argparse
import signal
import time
import traceback
import logging
from typing import Optional

# Disable output buffering for real-time logs
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    TrainingArguments,
    Seq2SeqTrainer,
    Trainer,
    DataCollatorForSeq2Seq,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
import torch.nn as nn

# Import config and CFPR wrapper
try:
    from . import config
    # Only import JAX/Flax wrapper if TPU is enabled
    if config.USE_TPU:
        from .flax_cfpr_wrapper import FlaxCFPRIterativeT5
    else:
        FlaxCFPRIterativeT5 = None
except ImportError:
    # Fallback for when script is run directly (e.g., by accelerate)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import config
    # Only import JAX/Flax wrapper if TPU is enabled
    if config.USE_TPU:
        from flax_cfpr_wrapper import FlaxCFPRIterativeT5
    else:
        FlaxCFPRIterativeT5 = None

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Training timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

class EnhancedSeq2SeqTrainer(Seq2SeqTrainer):
    """Enhanced trainer with improved loss computation and optimization."""
    
    def __init__(self, label_smoothing: float = 0.1, max_grad_norm: float = 1.0, 
                 add_gradient_noise: bool = False, gradient_noise_scale: float = 0.001, **kwargs):
        super().__init__(**kwargs)
        self.label_smoothing = label_smoothing
        self.max_grad_norm = max_grad_norm
        self.add_gradient_noise = add_gradient_noise
        self.gradient_noise_scale = gradient_noise_scale
        
    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        """Compute loss with label smoothing and proper input handling."""
        # Clean inputs of any non-standard keys
        cleaned_inputs = {k: v for k, v in inputs.items() 
                         if k in ['input_ids', 'attention_mask', 'labels', 'decoder_input_ids']}
        
        # Handle label smoothing
        if 'labels' in cleaned_inputs and self.label_smoothing > 0:
            labels = cleaned_inputs['labels']
            # Apply label smoothing
            outputs = model(**{k: v for k, v in cleaned_inputs.items() if k != 'labels'})
            logits = outputs.logits
            
            # Compute smoothed loss
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=self.label_smoothing)
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            
            if return_outputs:
                outputs.loss = loss
                return (loss, outputs)
            return loss
        
        return super().compute_loss(model, cleaned_inputs, return_outputs, *args, **kwargs)
    
    def create_optimizer(self):
        """Create AdamW optimizer with proper beta parameters and weight decay."""
        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(self.model)
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in self.model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]
            
            # Use standard AdamW parameters instead of aggressive ones
            self.optimizer = AdamW(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                betas=(0.9, 0.999),  # Standard AdamW betas
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
        return self.optimizer
        
    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        """Create learning rate scheduler with warmup."""
        if self.lr_scheduler is None:
            warmup_steps = int(num_training_steps * self.args.warmup_ratio)
            self.lr_scheduler = get_linear_schedule_with_warmup(
                optimizer if optimizer is not None else self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )
        return self.lr_scheduler
        
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Training step with gradient clipping."""
        model.train()
        inputs = self._prepare_inputs(inputs)
        
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
            
        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training
            
        if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
            loss = loss / self.args.gradient_accumulation_steps
            
        if hasattr(self, 'use_apex') and self.use_apex:
            # Handle apex mixed precision if available
            try:
                from apex import amp
                with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                    scaled_loss.backward()
            except ImportError:
                self.accelerator.backward(loss)
        else:
            self.accelerator.backward(loss)
            
        # Add gradient noise if enabled
        if self.add_gradient_noise and self.gradient_noise_scale > 0:
            for param in model.parameters():
                if param.grad is not None:
                    noise = torch.randn_like(param.grad) * self.gradient_noise_scale
                    param.grad.add_(noise)
        
        # Apply gradient clipping
        if self.max_grad_norm > 0:
            if hasattr(self.accelerator, 'clip_grad_norm_'):
                self.accelerator.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                
        return loss.detach() / self.args.gradient_accumulation_steps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--train_data_path', required=True)
    parser.add_argument('--reload_path', required=True)
    parser.add_argument('--timeout', type=int, default=3600)
    parser.add_argument('--num_train_epochs', type=float, default=3.0)
    parser.add_argument('--per_device_train_batch_size', type=int, default=1)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=3)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--logging_steps', type=int, default=100)
    parser.add_argument('--max_input_length', type=int, default=2048)
    parser.add_argument('--max_target_length', type=int, default=600)
    parser.add_argument('--enable_token_filtering', action='store_true', help="Enable token filtering (either early or during training)")
    parser.add_argument('--filter_tokens_early', action='store_true', help="When True, sequences were already filtered during dataset generation. When False, filter them here during training.")
    parser.add_argument('--use_mixed_precision', action='store_true')
    parser.add_argument('--use_gradient_checkpointing', action='store_true')
    parser.add_argument('--tokenizer_dropout_enabled', action='store_true', help="Enable tokenizer BPE dropout.")
    parser.add_argument('--tokenizer_dropout_rate', type=float, default=0.1, help="Rate for tokenizer BPE dropout.")
    parser.add_argument('--flash_attention_enabled', action='store_true', help="Enable Flash Attention for memory efficiency.")
    parser.add_argument('--flash_attention_require_fp16_bf16', action='store_true', default=True, help="Require fp16/bf16 for Flash Attention.")
    parser.add_argument('--flash_attention_fallback_on_error', action='store_true', default=True, help="Fall back to standard attention on Flash Attention errors.")
    parser.add_argument('--dataloader_num_workers', type=int, default=0)
    parser.add_argument('--use_bf16', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--label_smoothing', type=float, default=0.1, help="Label smoothing factor")
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help="Maximum gradient norm for clipping")
    parser.add_argument('--eval_strategy', type=str, default='no', choices=['steps', 'epoch', 'no'])
    parser.add_argument('--eval_steps', type=int, default=500, help="Evaluation frequency")
    parser.add_argument('--save_strategy', type=str, default='no', choices=['steps', 'epoch', 'no'])
    
    # Causal LM specific arguments
    parser.add_argument('--is_causal_lm', action='store_true', help="Whether model is causal LM (decoder-only)")
    parser.add_argument('--model_type', type=str, default='seq2seq', choices=['seq2seq', 'causal_lm'], help="Model type")
    parser.add_argument('--max_length', type=int, default=4096, help="Max length for causal LM models")
    parser.add_argument('--add_gradient_noise', action='store_true', help="Add gradient noise during training")
    parser.add_argument('--gradient_noise_scale', type=float, default=0.001, help="Scale of gradient noise")
    
    # CFPR arguments
    parser.add_argument('--use_cfpr', action='store_true', help="Use CFPR (Cyclic Forward Pass Revision) wrapper")
    parser.add_argument('--cfpr_num_cycles_train', type=int, default=3, help="Number of CFPR cycles during training")
    parser.add_argument('--cfpr_controller_hidden_size', type=int, default=512, help="Hidden size for CFPR controller")
    parser.add_argument('--cfpr_show_visualization', action='store_true', help="Show CFPR visualization during training")
    
    args = parser.parse_args()
    
    setup_timeout(args.timeout)
    
    try:
        print(f"Loading model from {args.model_path}...", flush=True)
        print(f"Model type: {args.model_type}, Is causal LM: {args.is_causal_lm}, Use CFPR: {args.use_cfpr}", flush=True)
        
        if args.is_causal_lm or args.model_type == 'causal_lm':
            if args.use_cfpr:
                print("⚠️  CFPR wrapper not yet implemented for causal LM models", flush=True)
                model = AutoModelForCausalLM.from_pretrained(args.model_path)
                print("Loaded causal LM (decoder-only) model", flush=True)
            else:
                model = AutoModelForCausalLM.from_pretrained(args.model_path)
                print("Loaded causal LM (decoder-only) model", flush=True)
        else:
            if args.use_cfpr:
                print("🔄 Loading model with CFPR wrapper...", flush=True)
                cfpr_config = {
                    'num_cycles_train': args.cfpr_num_cycles_train,
                    'num_cycles_inference': args.cfpr_num_cycles_train,  # Use same for training
                    'adaptive_stopping_inference': False,  # Disable for training consistency
                    'convergence_threshold': 0.98,
                    'controller_hidden_size': args.cfpr_controller_hidden_size,
                    'show_visualization': args.cfpr_show_visualization
                }
                model = FlaxCFPRIterativeT5.from_pretrained(args.model_path, cfpr_config=cfpr_config)
                print(f"✓ Loaded seq2seq model with CFPR ({args.cfpr_num_cycles_train} cycles)", flush=True)
            else:
                model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
                print("Loaded seq2seq (encoder-decoder) model", flush=True)
        
        # Load tokenizer with optional dropout
        sp_model_kwargs = {}
        if args.tokenizer_dropout_enabled and args.tokenizer_dropout_rate > 0.0:
            sp_model_kwargs = {"enable_sampling": True, "alpha": args.tokenizer_dropout_rate}
            print(f"Tokenizer BPE dropout enabled with rate (alpha): {args.tokenizer_dropout_rate}. Passing sp_model_kwargs: {sp_model_kwargs}")
        
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, **(sp_model_kwargs if sp_model_kwargs else {}))
        
        # Fix padding token for causal LM models
        if args.is_causal_lm or args.model_type == 'causal_lm':
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                print(f"Set pad_token to eos_token for causal LM: {tokenizer.pad_token}")
        
        print(f"Tokenizer pad token ID: {tokenizer.pad_token_id}")
        print(f"Tokenizer EOS token ID: {tokenizer.eos_token_id}")
        
        if not (args.is_causal_lm or args.model_type == 'causal_lm'):
            print(f"Model decoder start token ID: {model.config.decoder_start_token_id}")        
        
        # Apply Flash Attention if enabled and supported
        flash_enabled = hasattr(args, 'flash_attention_enabled') and args.flash_attention_enabled
        
        if flash_enabled:
            print(f"Attempting to enable Flash Attention...", flush=True)
            try:
                # Import the enable function with multiple fallback strategies
                enable_flash_attention_for_model = None
                
                # Strategy 1: Direct module import
                try:
                    from modules.flash_attention_patch import enable_flash_attention_for_model
                    print("✓ Flash Attention module imported successfully (modules.flash_attention_patch)", flush=True)
                except ImportError as e1:
                    print(f"Import attempt 1 failed: {e1}", flush=True)
                    
                    # Strategy 2: src.modules import
                    try:
                        from src.modules.flash_attention_patch import enable_flash_attention_for_model
                        print("✓ Flash Attention module imported successfully (src.modules.flash_attention_patch)", flush=True)
                    except ImportError as e2:
                        print(f"Import attempt 2 failed: {e2}", flush=True)
                        
                        # Strategy 3: Path manipulation and direct import
                        try:
                            # Try to add various possible paths for Kaggle environment
                            possible_paths = [
                                '/kaggle/working/src/modules',
                                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'modules'),
                                os.path.dirname(__file__),  # Same directory as training_worker
                                '/kaggle/working/src',
                            ]
                            
                            for src_path in possible_paths:
                                if os.path.exists(src_path) and src_path not in sys.path:
                                    sys.path.insert(0, src_path)
                                    print(f"Added to sys.path: {src_path}", flush=True)
                            
                            print(f"Current working directory: {os.getcwd()}", flush=True)
                            print(f"__file__ location: {__file__}", flush=True)
                            
                            # Try the import again
                            from flash_attention_patch import enable_flash_attention_for_model
                            print("✓ Flash Attention module imported successfully (flash_attention_patch)", flush=True)
                        except ImportError as e3:
                            print(f"⚠ All Flash Attention import strategies failed. Final error: {e3}", flush=True)
                            print("Flash Attention will be disabled for this training session", flush=True)
                            enable_flash_attention_for_model = None
                
                # If we successfully imported the function, try to apply it
                if enable_flash_attention_for_model is not None:
                    optimized_config = {
                        'flash_attention': {
                            'enabled': flash_enabled,
                            'require_fp16_bf16': getattr(args, 'flash_attention_require_fp16_bf16', True),
                            'fallback_on_error': getattr(args, 'flash_attention_fallback_on_error', True),
                        },
                        'model_type': args.model_type
                    }
                    success = enable_flash_attention_for_model(model, optimized_config)
                    if success:
                        print("✓ Optimized attention ENABLED for training - will use best available backend", flush=True)
                    else:
                        print("⚠ Optimized attention could NOT be enabled - using standard attention", flush=True)
                else:
                    print("⚠ Optimized attention module could not be imported - using standard attention", flush=True)
                    
            except Exception as e:
                print(f"⚠ Flash Attention setup failed with unexpected error: {e}", flush=True)
                print("Using standard attention as fallback", flush=True)
        else:
            print("Optimized attention disabled in configuration - using standard attention", flush=True)
        
        # Trainer will handle enabling gradient checkpointing on the model based on TrainingArguments
        # Manual enabling here can sometimes conflict if not perfectly aligned.
        if args.use_gradient_checkpointing:
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                print("Enabled model.gradient_checkpointing_enable()", flush=True)
            if hasattr(model, 'encoder') and hasattr(model.encoder, 'gradient_checkpointing'):
                model.encoder.gradient_checkpointing = True
            if hasattr(model, 'decoder') and hasattr(model.decoder, 'gradient_checkpointing'):
                model.decoder.gradient_checkpointing = True
        
        print(f"Loading dataset from {args.train_data_path}...", flush=True)
        # Import load_from_disk locally to avoid JAX initialization at module level
        from datasets import load_from_disk
        full_dataset = load_from_disk(args.train_data_path)
        
        if 'train' in full_dataset:
            train_dataset = full_dataset['train']
            eval_dataset = full_dataset.get('test', None)
        else:
            train_dataset = full_dataset
            eval_dataset = None
            
        # Create proper validation split if needed (only if eval_strategy != 'no')
        if args.eval_strategy != 'no' and (eval_dataset is None or len(eval_dataset) == 0):
            # Use 5-10% of training data for validation, minimum 50 samples
            eval_size = max(50, min(int(0.1 * len(train_dataset)), 500))
            eval_indices = list(range(min(eval_size, len(train_dataset))))
            eval_dataset = train_dataset.select(eval_indices)
            # Remove eval samples from training set to prevent data leakage
            train_indices = list(range(len(eval_indices), len(train_dataset)))
            train_dataset = train_dataset.select(train_indices)
        elif args.eval_strategy == 'no':
            eval_dataset = None
        
        print(f"Train dataset size: {len(train_dataset)}", flush=True)
        if eval_dataset is not None:
            print(f"Eval dataset size: {len(eval_dataset)} {'(minimal for TTT)' if len(eval_dataset) <= 10 else ''}", flush=True)
        else:
            print("Eval dataset: None (evaluation disabled)", flush=True)
        
        def preprocess_function_seq2seq(examples):
            """Preprocess function for seq2seq models with proper tokenization and optional filtering."""
            inputs = examples["prompt"]
            targets = examples["correct_answer"]
            
            try:
                # If token filtering is enabled and early filtering is disabled, check lengths before tokenization to filter out
                if args.enable_token_filtering and not args.filter_tokens_early:
                    # First tokenize without truncation to get actual lengths
                    test_inputs = tokenizer(inputs, truncation=False, padding=False)
                    test_targets = tokenizer(targets, truncation=False, padding=False)
                    
                    # Create masks for sequences that fit within limits
                    input_lengths = [len(inp) for inp in test_inputs["input_ids"]]
                    target_lengths = [len(tgt) for tgt in test_targets["input_ids"]]
                    
                    valid_mask = [
                        inp_len <= args.max_input_length and tgt_len <= args.max_target_length
                        for inp_len, tgt_len in zip(input_lengths, target_lengths)
                    ]
                    
                    # Filter to only valid sequences
                    if not any(valid_mask):
                        # All sequences are too long, return empty batch
                        return {"input_ids": [], "attention_mask": [], "labels": []}
                    
                    # Filter inputs and targets
                    inputs = [inp for inp, valid in zip(inputs, valid_mask) if valid]
                    targets = [tgt for tgt, valid in zip(targets, valid_mask) if valid]
                    
                    if len(inputs) < len(examples["prompt"]):
                        filtered_count = len(examples["prompt"]) - len(inputs)
                        print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Filtered {filtered_count} sequences exceeding token limits", flush=True)

                # Tokenize inputs (with truncation as fallback)
                model_inputs = tokenizer(
                    inputs,
                    max_length=args.max_input_length,
                    truncation=True,
                    padding=False
                )

                # Tokenize targets properly - use the targets directly, not text_target
                # text_target is for models with separate encoder/decoder vocabularies
                with tokenizer.as_target_tokenizer():
                    labels = tokenizer(
                        targets,
                        max_length=args.max_target_length,
                        truncation=True,
                        padding=False
                    )["input_ids"]

                # Replace padding token id's in labels with -100 for proper loss computation
                labels = [[(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels]
                model_inputs["labels"] = labels
                return model_inputs
                
            except Exception as e:
                logger.error(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Error during tokenization: {e}")
                if inputs:
                    logger.error(f"Input sample: {inputs[0][:500]}")
                if targets:
                    logger.error(f"Target sample: {targets[0][:500]}")
                raise

        def preprocess_function_causal_lm(examples):
            """Preprocess function for causal LM models."""
            inputs = examples["prompt"]
            targets = examples["correct_answer"]
            
            try:
                # For causal LM, combine input and target into single sequence
                # Format: "<prompt> <response_template> <target>"
                combined_texts = []
                prompt_lengths = []
                
                for inp, tgt in zip(inputs, targets):
                    # Add response template to separate prompt from answer
                    combined_text = f"{inp} Output: {tgt}"
                    combined_texts.append(combined_text)
                    
                    # Calculate prompt length for masking
                    prompt_with_template = f"{inp} Output:"
                    prompt_tokens = tokenizer(prompt_with_template, add_special_tokens=False)["input_ids"]
                    prompt_lengths.append(len(prompt_tokens))
                
                # Tokenize combined sequences with padding=False (will be handled by data collator)
                model_inputs = tokenizer(
                    combined_texts,
                    max_length=args.max_length,
                    truncation=True,
                    padding=False,
                    return_tensors=None  # Keep as lists for now
                )
                
                # Create labels with proper masking
                labels = []
                for i, (input_ids, prompt_length) in enumerate(zip(model_inputs["input_ids"], prompt_lengths)):
                    # Copy input_ids to create labels
                    label = input_ids.copy()
                    
                    # Mask prompt tokens (set to -100 to ignore in loss)
                    for j in range(min(prompt_length, len(label))):
                        label[j] = -100
                    
                    labels.append(label)
                
                model_inputs["labels"] = labels
                return model_inputs
                
            except Exception as e:
                logger.error(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Error during causal LM tokenization: {e}")
                if inputs:
                    logger.error(f"Input sample: {inputs[0][:500]}")
                if targets:
                    logger.error(f"Target sample: {targets[0][:500]}")
                raise
        
        # Choose appropriate preprocessing function
        if args.is_causal_lm or args.model_type == 'causal_lm':
            preprocess_function = preprocess_function_causal_lm
        else:
            preprocess_function = preprocess_function_seq2seq
        
        print("Preprocessing datasets...", flush=True)
        train_remove_cols = [col for col in ["prompt", "correct_answer"] if col in train_dataset.column_names]
        
        tokenized_train = train_dataset.map(
            preprocess_function, 
            batched=True,
            remove_columns=train_remove_cols,
            desc="Preprocessing Train Data"
        )
        
        if eval_dataset is not None:
            eval_remove_cols = [col for col in ["prompt", "correct_answer"] if col in eval_dataset.column_names]
            tokenized_eval = eval_dataset.map(
                preprocess_function, 
                batched=True,
                remove_columns=eval_remove_cols,
                desc="Preprocessing Eval Data"
            )
        else:
            tokenized_eval = None
        
        actual_fp16_enabled = args.use_mixed_precision and not args.use_bf16 and not torch.cuda.is_bf16_supported()
        actual_bf16_enabled = args.use_bf16 or (args.use_mixed_precision and torch.cuda.is_bf16_supported())

        # Choose appropriate data collator
        if args.is_causal_lm or args.model_type == 'causal_lm':
            # Use a custom data collator that handles labels properly for causal LM
            from dataclasses import dataclass
            from typing import Any, Dict, List, Union
            
            @dataclass
            class DataCollatorForCausalLM:
                tokenizer: Any
                pad_to_multiple_of: Optional[int] = None
                return_tensors: str = "pt"
                
                def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
                    # Extract input_ids and labels
                    input_ids = [feature["input_ids"] for feature in features]
                    labels = [feature["labels"] for feature in features]
                    attention_mask = [feature.get("attention_mask") for feature in features if "attention_mask" in feature]
                    
                    # Pad input_ids and labels to the same length
                    batch = self.tokenizer.pad(
                        {"input_ids": input_ids},
                        padding=True,
                        pad_to_multiple_of=self.pad_to_multiple_of,
                        return_tensors=self.return_tensors
                    )
                    
                    # Pad labels separately to match input_ids length
                    max_length = batch["input_ids"].shape[1]
                    padded_labels = []
                    for label in labels:
                        padded_label = label + [-100] * (max_length - len(label))
                        padded_labels.append(padded_label)
                    
                    batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
                    return batch
            
            data_collator = DataCollatorForCausalLM(
                tokenizer=tokenizer,
                pad_to_multiple_of=8 if actual_bf16_enabled or actual_fp16_enabled else None,
                return_tensors="pt"
            )
        else:
            data_collator = DataCollatorForSeq2Seq(
                tokenizer=tokenizer,
                model=model,
                label_pad_token_id=-100,  # Use -100 for proper loss computation
                pad_to_multiple_of=8 if actual_bf16_enabled or actual_fp16_enabled else None,
                return_tensors="pt"
            )
        
        # Training Arguments matching the working notebook structure
        use_gc = args.use_gradient_checkpointing
        use_bf16 = actual_bf16_enabled
        use_fp16 = actual_fp16_enabled

        gc_kwargs = {}
        if use_gc:
            # DDP requires non-reentrant gradient checkpointing
            gc_kwargs['use_reentrant'] = False
            print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Enabling non-reentrant gradient checkpointing.", flush=True)

        training_args_dict = {
            "output_dir": args.reload_path,
            "num_train_epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gradient_checkpointing": use_gc,
            "fp16": use_fp16,
            "bf16": use_bf16,
#            "ddp_find_unused_parameters": False if use_gc else None,
            "ddp_find_unused_parameters": True if use_gc else None,
            "logging_strategy": "steps",
            "logging_steps": args.logging_steps,
            "eval_strategy": args.eval_strategy,
            "eval_steps": args.eval_steps if args.eval_strategy == 'steps' else None,
            "save_strategy": args.save_strategy,
            "save_steps": args.save_steps if args.save_strategy == 'steps' else None,
            "save_total_limit": 2 if args.save_strategy != 'no' else 0,
            "load_best_model_at_end": args.eval_strategy != 'no' and args.save_strategy != 'no',
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "report_to": "none",
            "seed": args.seed,
            "data_seed": args.seed,
            "dataloader_num_workers": args.dataloader_num_workers,
            "dataloader_pin_memory": True,
            "remove_unused_columns": False,
            "prediction_loss_only": True,  # Only compute loss during evaluation
        }
        
        if use_gc:
            training_args_dict["gradient_checkpointing_kwargs"] = gc_kwargs
        
        # Print final settings for these critical args
        print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Final TrainingArguments settings:", flush=True)
        # print(f"  gradient_checkpointing: {training_args_dict['gradient_checkpointing']}", flush=True)
        # print(f"  ddp_find_unused_parameters: {training_args_dict['ddp_find_unused_parameters']}", flush=True)

        # Use appropriate training arguments and trainer based on model type
        if args.is_causal_lm or args.model_type == 'causal_lm':
            training_args = TrainingArguments(**training_args_dict)
            
            # Create a causal LM trainer (extended from base Trainer)
            class EnhancedCausalLMTrainer(Trainer):
                def __init__(self, max_grad_norm=1.0, add_gradient_noise=False, gradient_noise_scale=0.001, **kwargs):
                    super().__init__(**kwargs)
                    self.max_grad_norm = max_grad_norm
                    self.add_gradient_noise = add_gradient_noise
                    self.gradient_noise_scale = gradient_noise_scale
                
                def training_step(self, model, inputs, num_items_in_batch=None):
                    """Training step with gradient clipping for causal LM."""
                    model.train()
                    inputs = self._prepare_inputs(inputs)
                    
                    with self.compute_loss_context_manager():
                        loss = self.compute_loss(model, inputs)
                        
                    if self.args.n_gpu > 1:
                        loss = loss.mean()
                        
                    if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
                        loss = loss / self.args.gradient_accumulation_steps
                        
                    self.accelerator.backward(loss)
                    
                    # Add gradient noise if enabled
                    if self.add_gradient_noise and self.gradient_noise_scale > 0:
                        for param in model.parameters():
                            if param.grad is not None:
                                noise = torch.randn_like(param.grad) * self.gradient_noise_scale
                                param.grad.add_(noise)
                        
                    # Apply gradient clipping
                    if self.max_grad_norm > 0:
                        if hasattr(self.accelerator, 'clip_grad_norm_'):
                            self.accelerator.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                        else:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                            
                    return loss.detach() / self.args.gradient_accumulation_steps
            
            trainer = EnhancedCausalLMTrainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_eval,
                tokenizer=tokenizer,
                data_collator=data_collator,
                max_grad_norm=args.max_grad_norm,
                add_gradient_noise=args.add_gradient_noise,
                gradient_noise_scale=args.gradient_noise_scale,
            )
        else:
            training_args = Seq2SeqTrainingArguments(**training_args_dict)
            
            trainer = EnhancedSeq2SeqTrainer(
                model=model,
                args=training_args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_eval,  # Will be None if eval_strategy is 'no'
                tokenizer=tokenizer,
                data_collator=data_collator,
                label_smoothing=args.label_smoothing,
                max_grad_norm=args.max_grad_norm,
                add_gradient_noise=args.add_gradient_noise,
                gradient_noise_scale=args.gradient_noise_scale,
            )
        
        logger.info("Starting training...")
        
        # Set random seeds for reproducibility
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
            
        try:
            train_result = trainer.train()
            logger.info("Training completed successfully")
            
            # Log training metrics
            if hasattr(train_result, 'metrics'):
                for key, value in train_result.metrics.items():
                    logger.info(f"{key}: {value}")
                    
        except Exception as e:
            logger.error(f"Training failed: {e}")
            traceback.print_exc()
            raise
        
        # Save Final Model (Trainer handles saving only on rank 0 in DDP)
        print(f"Saving final model to {args.reload_path} (only on rank 0)...", flush=True)
        trainer.save_model()  # Saves to args.output_dir (which is args.reload_path)

        # Save tokenizer separately only on main process (rank 0)
        if hasattr(trainer, 'is_world_process_zero') and trainer.is_world_process_zero():
            print(f"Saving tokenizer to {args.reload_path} (rank 0)...", flush=True)
            tokenizer.save_pretrained(args.reload_path)
            print("Tokenizer saved (rank 0).", flush=True)
        elif not hasattr(trainer, 'is_world_process_zero'):
            # Fallback for non-distributed case
            tokenizer.save_pretrained(args.reload_path)
        
        import glob
        checkpoint_dirs = glob.glob(os.path.join(args.reload_path, "checkpoint-*"))
        if checkpoint_dirs:
            from . import config as _config_mod
            if _config_mod.PRESERVE_FINETUNED_MODEL:
                print(f"Preservation enabled; leaving {len(checkpoint_dirs)} checkpoint dirs intact in {args.reload_path}.", flush=True)
            else:
                for checkpoint_dir in checkpoint_dirs:
                    try:
                        import shutil
                        shutil.rmtree(checkpoint_dir)
                        print(f"Cleaned up checkpoint directory: {checkpoint_dir}", flush=True)
                    except Exception as e:
                        print(f"Warning: Could not clean up {checkpoint_dir}: {e}", flush=True)
        
        print("Training completed successfully!", flush=True)
        
    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    finally:
        signal.alarm(0)

if __name__ == "__main__":
    main()