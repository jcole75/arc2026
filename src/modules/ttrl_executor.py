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

from .config import get_ttrl_config, USE_TPU, RELOAD_PATH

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
        self.work_dir = Path(work_dir)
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
        if USE_TPU:
            # Set up TPU environment before importing JAX
            import os
            os.environ['JAX_PLATFORMS'] = ''
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
            os.environ['TPU_LIBRARY_PATH'] = '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so'
            
            # Import JAX models for TPU
            import jax
            import jax.numpy as jnp
            from transformers import FlaxAutoModelForSeq2SeqLM, AutoTokenizer
            
            logger.info(f"Loading standard T5 model for TTRL: {model_path}")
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
        
        if USE_TPU:
            # Use Flax implementation - run in subprocess to avoid JAX conflicts
            script_path = Path(__file__).parent / "flax_beam_search_inference.py"
            cmd = [
                sys.executable, str(script_path),
                '--model_path', str(Path(ttt_model_path).resolve()),
                '--input_file', str(Path(training_dataset_path).resolve()),
                '--output_file', str(output_file.resolve()),
                '--batch_size', str(beam_config.get('batch_size', 4)),
                '--num_beams', str(beam_config.get('num_beams', 8)),
                '--num_return_sequences', str(beam_config.get('num_return_sequences', 6)),
                '--diversity_penalty', str(beam_config.get('diversity_penalty', 1.0)),
                '--num_beam_groups', str(beam_config.get('num_beam_groups', 2)),
                '--temperature', str(beam_config.get('temperature', 1.2))
            ]
            
            # Add diverse beam search flag if enabled
            if beam_config.get('num_beam_groups', 1) > 1 or beam_config.get('diversity_penalty', 0.0) > 0:
                cmd.append('--use_diverse_beam_search')
            
            # Add per-task sampling configuration
            if beam_config.get('samples_per_task') is not None:
                # Use per-task intelligent sampling
                cmd.extend(['--samples_per_task', str(beam_config['samples_per_task'])])
                cmd.extend(['--selection_strategy', beam_config.get('selection_strategy', 'max_diff')])
                cmd.extend(['--diff_method', beam_config.get('diff_method', 'rowwise_char')])
                logger.info(f"Using per-task sampling: {beam_config['samples_per_task']} samples per task")
                logger.info(f"Selection strategy: {beam_config.get('selection_strategy', 'max_diff')}")
                logger.info(f"Difference method: {beam_config.get('diff_method', 'rowwise_char')}")
            else:
                logger.info("No per-task sampling configured, using full dataset")
            
            # Add exclude_when_first_correct configuration
            if beam_config.get('exclude_when_first_correct', True):
                cmd.append('--exclude_when_first_correct')
                logger.info("Excluding items where first candidate is already correct")
            else:
                logger.info("Including all items regardless of first candidate correctness")
            
            logger.info(f"Running beam search command: {' '.join(cmd)}")
            
            # Set up environment for subprocess to inherit TPU settings
            env = os.environ.copy()
            env.update({
                'JAX_PLATFORMS': '',
                'TF_CPP_MIN_LOG_LEVEL': '3',
                'TPU_LIBRARY_PATH': '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so'
            })
            
            try:
                # Run subprocess with real-time output streaming
                logger.info("Starting beam search subprocess...")
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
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
                        print(f"[TTRL Beam Search] {output.strip()}")
                        output_lines.append(output.strip())
                
                # Wait for process to complete
                return_code = process.poll()
                if return_code != 0:
                    raise subprocess.CalledProcessError(return_code, cmd)
                
                logger.info("Beam search completed successfully")
                dpo_dataset_path = str(output_file.resolve())
                
                # Save inspection copy of the DPO training dataset in persistent location
                if os.path.exists(dpo_dataset_path):
                    # Create persistent inspection directory at repo root
                    repo_root = Path(__file__).resolve().parents[2]
                    inspection_dir = os.path.join(str(repo_root), "ttrl_datasets")
                    os.makedirs(inspection_dir, exist_ok=True)
                    
                    # Include timestamp and model name for uniqueness
                    from datetime import datetime
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_basename = os.path.basename(self.model_path)
                    inspection_filename = f"ttrl_dpo_{model_basename}_{timestamp}.csv"
                    inspection_dpo_path = os.path.join(inspection_dir, inspection_filename)
                    
                    import shutil
                    shutil.copy2(dpo_dataset_path, inspection_dpo_path)
                    logger.info(f"DPO training dataset inspection copy saved: {inspection_dpo_path}")
                    
                    # Log basic stats about the DPO dataset
                    try:
                        import pandas as pd
                        dpo_df = pd.read_csv(dpo_dataset_path)
                        logger.info(f"Generated DPO training pairs: {len(dpo_df)} pairs")
                        if 'original_task_id' in dpo_df.columns:
                            unique_tasks = dpo_df['original_task_id'].nunique()
                            avg_pairs_per_task = len(dpo_df) / unique_tasks if unique_tasks > 0 else 0
                            logger.info(f"DPO pairs distribution: {unique_tasks} tasks, avg {avg_pairs_per_task:.1f} pairs per task")

                        # Also generate an HTML inspection report that includes incorrect answers
                        try:
                            repo_root = Path(__file__).resolve().parents[2]
                            sys.path.insert(0, str(repo_root))
                            from generate_ttrl_inspection import create_ttrl_inspection_report  # type: ignore
                            html_name = f"ttrl_inspection_{model_basename}_ttrl_{timestamp}.html"
                            html_path = os.path.join(inspection_dir, html_name)
                            create_ttrl_inspection_report(dpo_df, html_path, f"{model_basename}_ttrl")
                            # Print a user-facing line so notebooks/CLI capture it
                            print(f"    📊 TTRL DPO inspection report: {html_path}")
                        except Exception as rep_e:
                            logger.warning(f"Could not create TTRL DPO inspection HTML: {rep_e}")
                    except Exception as e:
                        logger.warning(f"Could not analyze DPO dataset stats: {e}")
                
            except subprocess.CalledProcessError as e:
                logger.error(f"Beam search failed with return code {e.returncode}")
                if hasattr(e, 'stdout') and e.stdout:
                    logger.error(f"Beam search stdout: {e.stdout}")
                if hasattr(e, 'stderr') and e.stderr:
                    logger.error(f"Beam search stderr: {e.stderr}")
                raise RuntimeError(f"Beam search failed: {e}")
        else:
            # Direct in-process PyTorch implementation (no subprocess required)
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                import torch
                from .torch_beam_search_inference import run_beam_search_for_ttrl as torch_run_beam_search
            except Exception as e:
                raise RuntimeError(f"Failed importing PyTorch TTRL beam search dependencies: {e}")

            logger.info("Running PyTorch beam search candidate generation (GPU/CPU path)")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            logger.info(f"Using device: {device}")

            # Load model/tokenizer (TTT fine-tuned weights if provided)
            model = AutoModelForSeq2SeqLM.from_pretrained(ttt_model_path).to(device)
            tokenizer = AutoTokenizer.from_pretrained(ttt_model_path)

            # Diverse beam search activation logic similar to Flax path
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
        temp_output_model_path = self.work_dir / f"{os.path.basename(self.model_path)}_ttrl_dpo_tmp"
        output_model_path = temp_output_model_path  # used for training script output
            
        logger.info("Starting DPO training for TTRL")
        logger.info(f"DPO config: {dpo_config}")
        logger.info(f"Input model: {input_model_path}")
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
                'output_dir': str(output_model_path),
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
        if USE_TPU:
            script_path = Path(__file__).parent / "flax_dpo_trainer.py"
        else:
            script_path = Path(__file__).parent / "torch_dpo_trainer.py"
        # Use absolute path for config to avoid cwd-relative issues in subprocess
        cmd = [sys.executable, str(script_path), str(dpo_config_path.resolve())]
        
        logger.info(f"Running DPO training command: {' '.join(cmd)}")
        
        # Set up environment for subprocess to inherit TPU settings
        env = os.environ.copy()
        if USE_TPU:
            env.update({
                'JAX_PLATFORMS': '',
                'TF_CPP_MIN_LOG_LEVEL': '3',
                'TPU_LIBRARY_PATH': '/home/jcole75/.local/lib/python3.8/site-packages/libtpu/libtpu.so'
            })
        
        try:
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
        
        # Verify output model exists
        if not output_model_path.exists():
            raise RuntimeError(f"DPO training completed but output model not found: {output_model_path}")

        # Copy/overwrite into final_output_dir (model_fine_tuned)
        try:
            import shutil
            if self.final_output_dir.exists():
                logger.info(f"Overwriting existing model directory: {self.final_output_dir}")
                # Remove existing contents but keep directory
                for root, dirs, files in os.walk(self.final_output_dir, topdown=False):
                    for name in files:
                        try:
                            os.remove(os.path.join(root, name))
                        except Exception as e:
                            logger.warning(f"Could not remove file {name}: {e}")
                    for name in dirs:
                        try:
                            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
                        except Exception as e:
                            logger.warning(f"Could not remove dir {name}: {e}")
            else:
                self.final_output_dir.mkdir(parents=True, exist_ok=True)

            # Copy new model artifacts
            for item in os.listdir(output_model_path):
                s = os.path.join(output_model_path, item)
                d = os.path.join(self.final_output_dir, item)
                if os.path.isdir(s):
                    shutil.copytree(s, d, dirs_exist_ok=True)
                else:
                    shutil.copy2(s, d)
            logger.info(f"DPO-trained model copied to final location: {self.final_output_dir}")
            print(f"    ✅ TTRL model written to: {self.final_output_dir}")

            # Clean up temporary DPO output model in work dir to avoid confusion
            try:
                shutil.rmtree(output_model_path, ignore_errors=True)
                logger.info(f"Cleaned temporary TTRL model artifacts from work dir: {output_model_path}")
            except Exception as ce:
                logger.warning(f"Failed to remove temporary TTRL model dir {output_model_path}: {ce}")
        except Exception as e:
            logger.error(f"Failed to copy DPO-trained model to final location: {e}")
            raise

        return str(self.final_output_dir)
    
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
        dpo_dataset_path = self.generate_beam_search_candidates(
            ttt_model_path, training_dataset_path
        )
        
        # Step 3: Run DPO training
        logger.info("Step 3: Running DPO training")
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
