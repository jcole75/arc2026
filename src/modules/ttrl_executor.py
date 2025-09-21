#!/usr/bin/env python3
"""
ttrl_executor.py - TTRL (Test-Time Reinforcement Learning) execution coordinator

This module coordinates the TTRL workflow:
1. Run beam search inference on training data to generate incorrect answers
2. Create DPO training dataset with correct/incorrect pairs
3. Run DPO training to improve model preferences
4. Return the TTRL-trained model for downstream tasks
"""

import os
import sys
import json
import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

from .config import get_ttrl_config, USE_TPU, USE_FLAX, RELOAD_PATH

logger = logging.getLogger(__name__)


class TTRLExecutor:
    """Executes TTRL workflow for a given model."""
    
    def __init__(self, model_path: str, work_dir: str, final_output_dir: str = None):
        """
        Initialize TTRL executor.
        
        Args:
            model_path: Path to the model to train with TTRL
            work_dir: Working directory for temporary files
        """
        self.model_path = model_path
        # Use absolute paths to avoid cwd-relative confusion in subprocesses
        self.work_dir = Path(work_dir).resolve()
        # Final output directory where the updated (DPO) model must reside.
        # Default: overwrite global RELOAD_PATH (model_fine_tuned) to avoid nested dirs.
        # Always use absolute path for final output location
        self.final_output_dir = Path(final_output_dir).resolve() if final_output_dir else Path(RELOAD_PATH).resolve()
        self.ttrl_config = get_ttrl_config(model_path)
        
        if self.ttrl_config is None:
            raise ValueError(f"TTRL configuration not found for model: {model_path}")
        
        # Create TTRL-specific directories
        self.ttrl_dir = self.work_dir / "ttrl"
        self.candidates_dir = self.ttrl_dir / "candidates" 
        self.dpo_dir = self.ttrl_dir / "dpo"
        self.models_dir = self.ttrl_dir / "models"
        
        for dir_path in [self.ttrl_dir, self.candidates_dir, self.dpo_dir, self.models_dir]:
                dir_path.mkdir(parents=True, exist_ok=True)
            
        logger.info(f"Initialized TTRL executor for model: {model_path}")
        logger.info(f"TTRL working directory: {self.ttrl_dir}")
    
    def _load_model_and_tokenizer(self, model_path: str):
        """Load model and tokenizer for inference/training."""
        if USE_FLAX:
            # Set up environment before importing JAX
            import os
            target_device = "tpu" if USE_TPU else "gpu"
            os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
            if target_device == "tpu":
                os.environ['JAX_PLATFORMS'] = ''
                os.environ['TPU_LIBRARY_PATH'] = '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so'
            else:
                os.environ.setdefault('JAX_PLATFORMS', 'cuda,cpu')
                os.environ.pop('TPU_LIBRARY_PATH', None)
            
            # Import JAX models for TPU/GPU
            import jax
            import jax.numpy as jnp
            from transformers import FlaxAutoModelForSeq2SeqLM, AutoTokenizer
            
            logger.info(f"Loading standard T5 model for TTRL ({target_device.upper()}): {model_path}")
            model = FlaxAutoModelForSeq2SeqLM.from_pretrained(
                model_path,
                dtype=jnp.float32
            )
            
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            return model, tokenizer
        else:
            # GPU/CPU models
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
            
            logger.info(f"Loading PyTorch model for TTRL: {model_path}")
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            return model, tokenizer
    
    def generate_beam_search_candidates(
        self, 
        ttt_model_path: str,
        training_dataset_path: str
    ) -> str:
        """
        Generate beam search candidates for DPO training.
        
        Args:
            ttt_model_path: Path to TTT-trained model
            training_dataset_path: Path to training dataset CSV
            
        Returns:
            Path to generated DPO dataset file
        """
        beam_config = self.ttrl_config['beam_search']
        
        output_file = self.candidates_dir / f"dpo_candidates_{os.path.basename(self.model_path)}.csv"
        
        # Get sampling configuration - using per-task sampling approach
        import pandas as pd
        ttt_df = pd.read_csv(training_dataset_path)
        total_ttt_samples = len(ttt_df)
        
        samples_per_task = beam_config.get('samples_per_task')
        if samples_per_task is not None:
            # Per-task sampling - get expected number of samples
            unique_tasks = ttt_df.get('task_id', pd.Series()).nunique() if 'task_id' in ttt_df.columns else 1
            expected_beam_samples = unique_tasks * samples_per_task
            logger.info(f"Per-task sampling: {samples_per_task} samples × {unique_tasks} tasks = ~{expected_beam_samples} beam search samples")
        else:
            logger.info("No per-task sampling configured, using full dataset")
        
        logger.info("Starting beam search candidate generation for TTRL")
        logger.info(f"Beam search config: {beam_config}")
        logger.info(f"Processing TTT dataset with {total_ttt_samples} samples")
        
        # Unified path: use PyTorch implementation (works on CPU/GPU). Simplifies TPU branch.
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
            from .torch_beam_search_inference import run_beam_search_for_ttrl as torch_run_beam_search
        except Exception as e:
            raise RuntimeError(f"Failed importing PyTorch TTRL beam search dependencies: {e}")

        logger.info("Running PyTorch beam search candidate generation (CPU/GPU path)")
        device = 'cuda' if (not USE_FLAX and torch.cuda.is_available()) else 'cpu'
        logger.info(f"Using device: {device}")

        # Load model/tokenizer (TTT fine-tuned weights if provided)
        model = AutoModelForSeq2SeqLM.from_pretrained(ttt_model_path).to(device)
        tokenizer = AutoTokenizer.from_pretrained(ttt_model_path)

        # Diverse beam search activation via generate() parameters
        use_diverse = (beam_config.get('num_beam_groups', 1) > 1 or beam_config.get('diversity_penalty', 0.0) > 0)

        dpo_dataset_path = torch_run_beam_search(
            model=model,
            tokenizer=tokenizer,
            dataset_file=training_dataset_path,
            output_file=str(output_file),
            batch_size=beam_config.get('batch_size', 4),
            num_beams=beam_config.get('num_beams', 8),
            num_return_sequences=beam_config.get('num_return_sequences', 6),
            diversity_penalty=beam_config.get('diversity_penalty', 1.0) if use_diverse else 0.0,
            num_beam_groups=beam_config.get('num_beam_groups', 2) if use_diverse else 1,
            max_input_length=3000,
            max_output_length=600,
            temperature=beam_config.get('temperature', 1.2),
            samples_per_task=beam_config.get('samples_per_task'),
            selection_strategy=beam_config.get('selection_strategy', 'max_diff'),
            diff_method=beam_config.get('diff_method', 'rowwise_char'),
            exclude_when_first_correct=beam_config.get('exclude_when_first_correct', True),
            prefer_unparsable_as_negative=beam_config.get('prefer_unparsable_as_negative', False),
        )
        logger.info("PyTorch beam search completed successfully")
        # Ensure absolute path for downstream subprocess
        dpo_dataset_path = str(Path(dpo_dataset_path).resolve())

        # Persist a copy and generate a user-facing HTML report with incorrect answers
        try:
            repo_root = Path(__file__).resolve().parents[2]
            inspection_dir = os.path.join(str(repo_root), "ttrl_datasets")
            os.makedirs(inspection_dir, exist_ok=True)
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_basename = os.path.basename(self.model_path)
            inspection_filename = f"ttrl_dpo_{model_basename}_{timestamp}.csv"
            inspection_dpo_path = os.path.join(inspection_dir, inspection_filename)
            import shutil
            shutil.copy2(dpo_dataset_path, inspection_dpo_path)
            logger.info(f"DPO training dataset inspection copy saved: {inspection_dpo_path}")

            # Load and generate HTML
            import pandas as pd
            dpo_df = pd.read_csv(dpo_dataset_path)
            try:
                sys.path.insert(0, str(repo_root))
                from generate_ttrl_inspection import create_ttrl_inspection_report  # type: ignore
                html_name = f"ttrl_inspection_{model_basename}_ttrl_{timestamp}.html"
                html_path = os.path.join(inspection_dir, html_name)
                create_ttrl_inspection_report(dpo_df, html_path, f"{model_basename}_ttrl")
                print(f"    📊 TTRL DPO inspection report: {html_path}")
            except Exception as rep_e:
                logger.warning(f"Could not create TTRL DPO inspection HTML: {rep_e}")
        except Exception as e:
            logger.warning(f"Failed to persist/generate TTRL inspection artifacts: {e}")
        
        logger.info(f"Generated DPO candidates: {dpo_dataset_path}")
        return dpo_dataset_path
    
    def run_dpo_training(
        self, 
        dpo_dataset_path: str,
        input_model_path: str
    ) -> str:
        """
        Run DPO training on the generated candidate dataset.
        
        Args:
            dpo_dataset_path: Path to DPO training dataset
            input_model_path: Path to input model (TTT-trained model)
            
        Returns:
            Path to DPO-trained model
        """
        dpo_config = self.ttrl_config['dpo_training']
        
        if not dpo_config.get('enabled', True):
            logger.info("DPO training disabled, skipping TTRL DPO phase")
            return input_model_path
        
        # Train into a temporary output directory, then copy OVER the final_output_dir (model_fine_tuned)
        # Write DPO output directly into final_output_dir (RELOAD_PATH)
        output_model_path = self.final_output_dir
            
        logger.info("Starting DPO training for TTRL")
        logger.info(f"DPO config: {dpo_config}")
        logger.info(f"Input model: {Path(input_model_path).resolve()}")
        logger.info(f"Temporary DPO output model dir: {output_model_path}")
        logger.info(f"Final model overwrite target: {self.final_output_dir}")
        
        # Create DPO training configuration file
        # Ensure absolute paths for model and dataset to avoid HF Hub lookup on relative names
        model_abs = str(Path(input_model_path).resolve())
        dataset_abs = str(Path(dpo_dataset_path).resolve())

        dpo_training_config = {
            'model_args': {
                'model_name_or_path': model_abs,
                'dtype': 'float32',
            },
            'data_args': {
                'train_file': dataset_abs,
                'max_source_length': 1024,
                'max_target_length': 128,
            },
            'training_args': {
                # Ensure absolute output path so trainer doesn't depend on cwd
                'output_dir': str(Path(output_model_path).resolve()),
                'per_device_train_batch_size': dpo_config.get('batch_size', 4),
                'learning_rate': dpo_config.get('learning_rate', 1e-6),
                'num_train_epochs': dpo_config.get('num_train_epochs', 1.0),
                'warmup_steps': dpo_config.get('warmup_steps', 50),
                'gradient_accumulation_steps': dpo_config.get('gradient_accumulation_steps', 2),
                'weight_decay': dpo_config.get('weight_decay', 0.0),
                'logging_steps': dpo_config.get('logging_steps', 50),
                'beta': dpo_config.get('beta', 0.1),
                'reference_free': dpo_config.get('reference_free', False),
            }
        }
        
        # Save DPO config
        dpo_config_path = self.dpo_dir / "dpo_training_config.json"
        self.dpo_dir.mkdir(parents=True, exist_ok=True)
        with open(dpo_config_path, 'w') as f:
            json.dump(dpo_training_config, f, indent=2)
        
        # Run DPO training script
        if USE_FLAX:
            target_device = "tpu" if USE_TPU else "gpu"
            script_path = Path(__file__).parent / "flax_dpo_trainer.py"
        else:
            script_path = Path(__file__).parent / "torch_dpo_trainer.py"
        # Use absolute path for config to avoid cwd-relative issues in subprocess
        cmd = [sys.executable, str(script_path), str(dpo_config_path.resolve())]
        
        logger.info(f"Running DPO training command: {' '.join(cmd)}")
        
        # Set up environment for subprocess to inherit TPU settings
        env = os.environ.copy()
        if USE_FLAX:
            env.update({
                'TF_CPP_MIN_LOG_LEVEL': env.get('TF_CPP_MIN_LOG_LEVEL', '3'),
                'FLAX_TARGET_DEVICE': target_device,
            })
            if target_device == 'tpu':
                env.update({
                    'JAX_PLATFORMS': '',
                    'TPU_LIBRARY_PATH': '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so',
                    'PJRT_DEVICE': 'TPU',
                    'CUDA_VISIBLE_DEVICES': '',
                })
            else:
                env.setdefault('JAX_PLATFORMS', 'cuda,cpu')
                env.pop('TPU_LIBRARY_PATH', None)
                env.pop('PJRT_DEVICE', None)
                env.pop('CUDA_VISIBLE_DEVICES', None)
        
        try:
            # Prepare/clean final output dir so trainer writes fresh files
            # IMPORTANT: Do not pre-clean if the input model path equals the output path,
            # because the trainer needs to load the base model before saving back.
            try:
                import shutil
                if Path(input_model_path).resolve() != output_model_path.resolve():
                    if output_model_path.exists():
                        logger.info(f"Overwriting existing model directory: {output_model_path}")
                        shutil.rmtree(output_model_path, ignore_errors=True)
                else:
                    logger.info("Input and output model paths are identical; skipping pre-clean to allow loading base model.")
            except Exception as ce:
                logger.warning(f"Could not pre-clean output dir {output_model_path}: {ce}")
            # Run DPO training subprocess with real-time output streaming
            logger.info("Starting DPO training subprocess...")
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(self.ttrl_dir),
                env=env,
                bufsize=1,
                universal_newlines=True
            )
            
            # Stream output in real-time
            output_lines = []
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    print(f"[TTRL DPO Training] {output.strip()}")
                    output_lines.append(output.strip())
            
            # Wait for process to complete
            return_code = process.poll()
            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, cmd)
            
            logger.info("DPO training completed successfully")
                
        except subprocess.CalledProcessError as e:
            logger.error(f"DPO training failed with return code {e.returncode}")
            if hasattr(e, 'stdout') and e.stdout:
                logger.error(f"DPO training stdout: {e.stdout}")
            if hasattr(e, 'stderr') and e.stderr:
                logger.error(f"DPO training stderr: {e.stderr}")
            raise RuntimeError(f"DPO training failed: {e}")
        
        # Verify output model exists at final location (RELOAD_PATH)
        if not output_model_path.exists():
            raise RuntimeError(f"DPO training completed but output model not found: {output_model_path}")
        print(f"    ✅ TTRL model written to: {output_model_path}")
        return str(output_model_path)
    
    def run_ttrl_workflow(
        self, 
        ttt_model_path: str, 
        training_dataset_path: str
    ) -> str:
        """
        Run the complete TTRL workflow.
        
        Args:
            ttt_model_path: Path to TTT-trained model to use as starting point
            training_dataset_path: Path to training dataset for beam search
            
        Returns:
            Path to final TTRL-trained model
        """
        logger.info(f"Starting TTRL workflow for model: {self.model_path}")
        logger.info(f"Using TTT-trained model: {ttt_model_path}")
        logger.info(f"Training dataset: {training_dataset_path}")
        
        # Step 1: Skip model loading - use subprocess to avoid JAX conflicts
        logger.info("Step 1: Preparing to run beam search in subprocess")
        
        # Step 2: Generate beam search candidates
        logger.info("Step 2: Generating beam search candidates")
        try:
            logger.info(f"Pre-DPO check: RELOAD_PATH exists? {self.final_output_dir.exists()} at {self.final_output_dir}")
            if self.final_output_dir.exists():
                files = list(self.final_output_dir.iterdir())
                logger.info(f"Pre-DPO RELOAD_PATH file count: {len(files)}")
        except Exception as _e:
            logger.warning(f"Could not list RELOAD_PATH before DPO: {_e}")
        dpo_dataset_path = self.generate_beam_search_candidates(
            ttt_model_path, training_dataset_path
        )
        
        # Step 3: Run DPO training
        logger.info("Step 3: Running DPO training")
        try:
            logger.info(f"Pre-clean check: RELOAD_PATH exists? {self.final_output_dir.exists()} at {self.final_output_dir}")
        except Exception:
            pass
        ttrl_model_path = self.run_dpo_training(dpo_dataset_path, ttt_model_path)
        
        logger.info(f"TTRL workflow completed successfully!")
        logger.info(f"Final TTRL model: {ttrl_model_path}")
        
        return ttrl_model_path


def run_ttrl_for_model(
    model_path: str,
    ttt_model_path: str, 
    training_dataset_path: str,
    work_dir: str
) -> Optional[str]:
    """
    Run TTRL workflow for a single model.
    
    Args:
        model_path: Original model path (for configuration lookup)
        ttt_model_path: Path to TTT-trained model
        training_dataset_path: Path to training dataset 
        work_dir: Working directory for TTRL files
        
    Returns:
        Path to TTRL-trained model, or None if TTRL is disabled/failed
    """
    ttrl_config = get_ttrl_config(model_path)
    
    if ttrl_config is None:
        logger.info(f"TTRL disabled for model: {model_path}")
        return None
    
    # Check compatibility requirements
    compatibility = ttrl_config.get('compatibility', {})
    requires_ttt = compatibility.get('requires_ttt', False)
    
    # Determine which model to use for TTRL
    if requires_ttt:
        if not os.path.exists(ttt_model_path):
            logger.warning(f"TTRL requires TTT but TTT model not found: {ttt_model_path}")
            return None
        base_model_for_ttrl = ttt_model_path
        logger.info(f"Using TTT model for TTRL: {ttt_model_path}")
    else:
        # Use original model if TTT is not required or not available
        base_model_for_ttrl = model_path
        if os.path.exists(ttt_model_path):
            base_model_for_ttrl = ttt_model_path
            logger.info(f"Using available TTT model for TTRL: {ttt_model_path}")
        else:
            logger.info(f"Using original model for TTRL (no TTT required): {model_path}")
    
    try:
        executor = TTRLExecutor(model_path, work_dir, final_output_dir=RELOAD_PATH)
        ttrl_model_path = executor.run_ttrl_workflow(base_model_for_ttrl, training_dataset_path)
        return ttrl_model_path
        
    except Exception as e:
        logger.error(f"TTRL workflow failed for model {model_path}: {e}")
        logger.exception("Full TTRL error traceback:")
        return None


def main():
    """CLI entry point for testing TTRL executor."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run TTRL workflow')
    parser.add_argument('--model_path', required=True, help='Original model path')
    parser.add_argument('--ttt_model_path', required=True, help='TTT-trained model path')
    parser.add_argument('--training_dataset', required=True, help='Training dataset CSV')
    parser.add_argument('--work_dir', required=True, help='Working directory')
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    result = run_ttrl_for_model(
        model_path=args.model_path,
        ttt_model_path=args.ttt_model_path,
        training_dataset_path=args.training_dataset,
        work_dir=args.work_dir
    )
    
    if result:
        print(f"TTRL completed successfully: {result}")
    else:
        print("TTRL failed or was skipped")
        sys.exit(1)


if __name__ == "__main__":
    main()
