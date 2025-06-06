# File: ./src/modules/training_worker.py

#!/usr/bin/env python3
"""Static training worker script for distributed training."""

import os
import sys
import warnings
import torch
import argparse
import signal
import time
import traceback
from random import randint

# Disable output buffering for real-time logs
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs

from transformers import (
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
from torch.optim import AdamW
try:
    from .tokenizer_utils import load_tokenizer
except ImportError:
    # Fallback for when script is run directly (e.g., in Kaggle)
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tokenizer_utils import load_tokenizer
from datasets import load_from_disk, Dataset

def timeout_handler(signum, frame):
    rank = os.getenv('LOCAL_RANK', 'N/A')
    print(f"[Rank {rank}] Training timeout reached, exiting...")
    sys.exit(1)

def setup_timeout(timeout_seconds):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(int(timeout_seconds))

class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
        cleaned_inputs = inputs.copy()
        if "num_items_in_batch" in cleaned_inputs:
            cleaned_inputs.pop("num_items_in_batch")
        return super().compute_loss(model, cleaned_inputs, return_outputs, *args, **kwargs)
    
    def create_optimizer(self):
        """Create AdamW optimizer with custom beta parameters."""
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
            
            self.optimizer = AdamW(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                betas=(0.95, 0.95),  # Custom beta parameters
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
        return self.optimizer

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
    parser.add_argument('--eval_steps', type=int, default=500)
    parser.add_argument('--logging_steps', type=int, default=100)
    parser.add_argument('--max_input_length', type=int, default=2048)
    parser.add_argument('--max_target_length', type=int, default=600)
    parser.add_argument('--use_mixed_precision', action='store_true')
    parser.add_argument('--use_gradient_checkpointing', action='store_true')
    parser.add_argument('--tokenizer_dropout_enabled', action='store_true', help="Enable tokenizer BPE dropout.")
    parser.add_argument('--tokenizer_dropout_rate', type=float, default=0.1, help="Rate for tokenizer BPE dropout.")
    parser.add_argument('--dataloader_num_workers', type=int, default=0)
    parser.add_argument('--use_bf16', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    setup_timeout(args.timeout)
    
    try:
        print(f"Loading model from {args.model_path}...", flush=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
        
        # Load tokenizer using centralized utility
        # Override dropout settings if provided via command line args
        override_kwargs = {}
        if args.tokenizer_dropout_enabled:
            override_kwargs = {"enable_sampling": True, "alpha": args.tokenizer_dropout_rate}
        
        tokenizer = load_tokenizer(args.model_path, mode='train', **override_kwargs)
        print(f"Tokenizer pad token ID: {tokenizer.pad_token_id}")
        print(f"Tokenizer EOS token ID: {tokenizer.eos_token_id}")
        print(f"Model decoder start token ID: {model.config.decoder_start_token_id}")        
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
        full_dataset = load_from_disk(args.train_data_path)
        
        if 'train' in full_dataset:
            train_dataset = full_dataset['train']
            eval_dataset = full_dataset.get('test', None)
        else:
            train_dataset = full_dataset
            eval_dataset = None
            
        if eval_dataset is None or len(eval_dataset) == 0:
            eval_dataset = train_dataset.select(range(min(10, len(train_dataset))))
        
        print(f"Train dataset size: {len(train_dataset)}", flush=True)
        print(f"Eval dataset size: {len(eval_dataset)} {'(minimal for TTT)' if len(eval_dataset) <= 10 else ''}", flush=True)
        
        def preprocess_function(examples):
            inputs = examples["prompt"]
            targets = examples["correct_answer"]
            
            try:
                model_inputs = tokenizer(
                    inputs,
                    max_length=args.max_input_length,
                    truncation=True,
                    padding=False
                )

                # Use text_target parameter for seq2seq tokenization (key difference!)
                labels = tokenizer(
                    text_target=targets,
                    max_length=args.max_target_length,
                    truncation=True,
                    padding=False
                )["input_ids"]

                model_inputs["labels"] = labels
                return model_inputs
            except Exception as e:
                print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Error during tokenization: {e}", file=sys.stderr)
                print(f"Input sample: {inputs[0][:500] if inputs else 'N/A'}", file=sys.stderr)
                print(f"Target sample: {targets[0][:500] if targets else 'N/A'}", file=sys.stderr)
                raise
        
        print("Preprocessing datasets...", flush=True)
        train_remove_cols = [col for col in ["prompt", "correct_answer"] if col in train_dataset.column_names]
        eval_remove_cols = [col for col in ["prompt", "correct_answer"] if col in eval_dataset.column_names]
        
        tokenized_train = train_dataset.map(
            preprocess_function, 
            batched=True,
            remove_columns=train_remove_cols,
            desc="Preprocessing Train Data"
        )
        tokenized_eval = eval_dataset.map(
            preprocess_function, 
            batched=True,
            remove_columns=eval_remove_cols,
            desc="Preprocessing Eval Data"
        )
        
        actual_fp16_enabled = args.use_mixed_precision and not args.use_bf16 and not torch.cuda.is_bf16_supported()
        actual_bf16_enabled = args.use_bf16 or (args.use_mixed_precision and torch.cuda.is_bf16_supported())

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=tokenizer.pad_token_id, # Good addition
            # Use the actual flags that will be passed to TrainingArguments
            pad_to_multiple_of=8 if actual_bf16_enabled or actual_fp16_enabled else None,
            # return_tensors="pt"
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
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gradient_checkpointing": use_gc,
            "fp16": use_fp16,
            "bf16": use_bf16,
            # DDP settings usually handled by accelerate
            "ddp_find_unused_parameters": False if use_gc else None,
            "logging_strategy": "steps",
            "logging_steps": args.logging_steps,
            "save_strategy": "no",      # Don't save checkpoints during training
            "save_total_limit": 0,      # Keep no checkpoints
            "report_to": "none",        # Disable reporting to wandb/etc.
            "seed": args.seed,
            "dataloader_num_workers": args.dataloader_num_workers,
            "remove_unused_columns": False,  # We removed them manually
        }
        
        if use_gc:
            training_args_dict["gradient_checkpointing_kwargs"] = gc_kwargs
        
        # Print final settings for these critical args
        print(f"[Rank {os.getenv('LOCAL_RANK', 'N/A')}] Final TrainingArguments settings:", flush=True)
        # print(f"  gradient_checkpointing: {training_args_dict['gradient_checkpointing']}", flush=True)
        # print(f"  ddp_find_unused_parameters: {training_args_dict['ddp_find_unused_parameters']}", flush=True)

        training_args = Seq2SeqTrainingArguments(**training_args_dict)
        
        trainer = CustomSeq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=None,  # Explicitly None like in working notebook
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        
        print("Starting training...", flush=True)
        train_result = trainer.train()
        print("Finished training.", flush=True)
        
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