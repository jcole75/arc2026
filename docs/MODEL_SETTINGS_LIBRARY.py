# Auto-generated from legacy config at commit 9dd01fafb3e77a099e8904e1ff3b1a6efa102b04

"""
Model Settings Library

Tokenizer Dropout Configuration:
--------------------------------
tokenizer_dropout controls BPE dropout during tokenization, which can improve robustness
and prevent overfitting by randomly dropping merge operations during training.

Structure:
    tokenizer_dropout: {
        'train': {
            'enabled': bool,              # Enable tokenizer dropout during training
            'rate': float,                # Dropout rate (alpha parameter for SentencePiece, typically 0.1-0.2)
            'apply_to_labels': bool,      # If True, apply dropout to labels as well as inputs
                                          # If False (default), labels use deterministic tokenization
        },
        'inference': {
            'enabled': bool,              # Enable tokenizer dropout during inference (for ensemble diversity)
            'rate': float,                # Dropout rate for inference (typically lower than training)
                                          # Note: 'apply_to_labels' is not used for inference since
                                          # no labels are tokenized during inference
        }
    }

Key Points:
- When tokenizer dropout is enabled for inputs but not labels (apply_to_labels=False),
  the model sees varied tokenizations of the same text during training, but targets are
  consistent. This is the default and recommended setting.
- Setting apply_to_labels=True makes both inputs and labels use the same dropout,
  which can be useful when you want labels to experience the same BPE variations as inputs.
  This ensures both are tokenized with the same randomly dropped merges.
- For seq2seq models, a separate label tokenizer is created when apply_to_labels=False.
- For causal LM models, apply_to_labels has no effect (input=label).
- During INFERENCE, apply_to_labels is NOT USED because no labels are tokenized.
  Only input prompts are tokenized; the model generates outputs which are then decoded.

Example Use Cases:
1. Standard training (default): {'train': {'enabled': True, 'rate': 0.2, 'apply_to_labels': False}}
   - Inputs get varied tokenizations, labels stay deterministic
   
2. Synchronized dropout: {'train': {'enabled': True, 'rate': 0.2, 'apply_to_labels': True}}
   - Both inputs and labels experience the same BPE dropout
   
3. Inference diversity: {'inference': {'enabled': True, 'rate': 0.1, 'apply_to_labels': False}}
   - Create diverse predictions for ensembling
"""

MODEL_SETTINGS = {
    'google/t5gemma-s-s-ul2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': False,  # Disable token filtering completely for this model
            'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.2,
                    'apply_to_labels': False,  # Use deterministic tokenization for labels
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            }
        },
        'training': {
            'self_ensemble_count': 2,
            'task_group_size': None,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 2 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 6 if not USE_TPU else 5,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        }
    },       
    '/kaggle/input/codet5-large': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 2600,
            'max_target_length': 550,
            'max_generation_length': 550,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 20 if not USE_TPU else 4,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Temporarily disabled for debugging empty outputs
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False,  # Iteratively TTT/AIRV across self-ensemble runs
            'airv_last_cycle_only': False      # When True (with iterative_ensemble_mode), apply AIRV only on final run
        }
    },
    '/kaggle/working/model_fine_tuned': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 2600,
            'max_target_length': 550,
            'max_generation_length': 550,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 3,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 2,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 20 if not USE_TPU else 4,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Temporarily disabled for debugging empty outputs
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    },    
    '/kaggle/input/lt5-arc': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3400,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': True,     # When token filtering is enabled, filter early since tokenizer dropout is disabled
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.03,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'train_batch_size': 8,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 500,
            'num_beams': 2,
            'num_return_sequences': 2,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,   # Temporarily disabled for debugging
            'diverse_num_groups': 2,           # Number of diverse groups
            'diverse_penalty': 0.8,            # Higher penalty for more diversity
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    },
    '/kaggle/input/codet5-small': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': False,  # Disable token filtering completely for this model
            'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.2,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            }
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 6 if not USE_TPU else 5,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False,
            'airv_last_cycle_only': False
        }
    },     
    '/kaggle/working/model_fine_tuned': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': False,  # Disable token filtering completely for this model
            'filter_tokens_early': False,    # When token filtering is enabled, avoid early filtering due to tokenizer dropout
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.2,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            }
        },
        'training': {
            'self_ensemble_count': 4,
            'task_group_size': 5,
            'model_averaging': False,  # Disabled because TTT is disabled (nothing to average)
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 6 if not USE_TPU else 5,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    },         
    '/kaggle/input/arc-lt5-large': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 2000,
            'max_target_length': 500,
            'max_generation_length': 500,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': True,     # When token filtering is enabled, filter early since tokenizer dropout is disabled
            'tokenizer_dropout': {
                'train': { 'enabled': False, 'rate': 0.1 },
                'inference': { 'enabled': False, 'rate': 0.1 }
            },
        },
        'training': {
            'self_ensemble_count': 2,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.03,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 40000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
            'min_ttt_augmentations': 4 if TEST_MODE else 90,
            'max_ttt_augmentations': 4 if TEST_MODE else 100,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 15,
            'num_beams': 2,
            'num_return_sequences': 2,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            'min_inference_augmentations': 4 if TEST_MODE else 90,
            'max_inference_augmentations': 4 if TEST_MODE else 100,
            # Diverse beam search settings
            'use_diverse_beam_search': False,   # Temporarily disabled for debugging
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,            # Moderate diversity penalty
            # GPU OOM handling settings
            'oom_reduction_factor': 0.5,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 3,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    },
    'Qwen/Qwen3-0.6B': {
        'general': {
            'model_type': 'causal_lm',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_length': 1200,
            'enable_token_filtering': False,
        },
        'training': {
            'self_ensemble_count': 1, 
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 8, 
            'gradient_checkpointing': True, 
            'use_bf16': True,
            'train_batch_size': 1,  # Larger batch for small model
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 10000,
            'logging_steps': 5,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 3,
            'num_beams': 1,  # Use sampling for causal LM
            'num_return_sequences': 1,
            'top_k': 40,
            'top_p': 0.9,
            'temperature': 0.8,
            'use_mixed_precision_inference': True,
            'use_diverse_beam_search': False,
            'oom_reduction_factor': 0.5,
            'min_batch_size': 1,
            'max_oom_retries': 3,
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    },
    'google-t5/t5-small': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 512,  # T5-small has smaller context
            'max_target_length': 256,
            'max_generation_length': 256,
            'enable_token_filtering': False,  # Disable token filtering initially
            'filter_tokens_early': False,
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 5e-4,  # Higher LR for small model
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 4,  # Smaller accumulation
            'gradient_checkpointing': False,  # Not needed for small model
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 4,  # Higher batch size for small model
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 5000,
            'logging_steps': 5,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 2000,
            'eval_batch_size': 16,  # Higher batch size for inference
            'num_beams': 2,  # Smaller beam size for speed
            'num_return_sequences': 2,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable for speed in testing
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.5,
            'min_batch_size': 1,
            'max_oom_retries': 3,
        }
    },
    'google/t5gemma-2b-2b-ul2-it': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 4000,  # Increased from 2600 to handle longer prompts
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 15 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 100000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 5000,
            'eval_batch_size': 1000 if not USE_TPU else 4,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable diverse beam search for T5Gemma compatibility
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    }, 
    'google/t5gemma-ml-ml-ul2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 3400,  # Increased from 2600 to handle longer prompts
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 15 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 75 if not USE_TPU else 4,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable diverse beam search for T5Gemma compatibility
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False
        }
    },     
    'google/t5gemma-9b-2b-ul2-it': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True, # Augmentation, Inference, Reversal, Voting pipeline
            'ttt_enabled': True,
            'max_input_length': 3400,  # Increased from 2600 to handle longer prompts
            'max_target_length': 800,
            'max_generation_length': 800,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': False,    # When token filtering is enabled, filter early (True) or during training/inference (False)
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': True,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': True,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 3e-5,
            'weight_decay': 0.0,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 16,
            'gradient_checkpointing': True,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 1 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 50000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 25 if not USE_TPU else 4,
            'num_beams': 1,
            'num_return_sequences': 1,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disable diverse beam search for T5Gemma compatibility
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
        }
    },
    'google/t5gemma-s-s-ul2': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': True,
            'ttt_enabled': True,
            'max_input_length': 3000,
            'max_target_length': 600,
            'max_generation_length': 600,
            'enable_token_filtering': False,  # Disable token filtering for T5Gemma initially
            'filter_tokens_early': False,
            'attn_implementation': 'eager',  # Use eager attention for T5Gemma as recommended
            'tokenizer_dropout': {
                'train': {
                    'enabled': False,
                    'rate': 0.1,
                },
                'inference': {
                    'enabled': False,
                    'rate': 0.1,
                }
            },
        },
        'training': {
            'self_ensemble_count': 1,
            'task_group_size': None,
            'model_averaging': False,
            'learning_rate': 5e-5,
            'weight_decay': 0.01,
            'num_train_epochs': 1,
            'gradient_accumulation_steps': 8,
            'gradient_checkpointing': False,
            'use_bf16': True,
            'use_fp16': False,
            'train_batch_size': 30 if not USE_TPU else 3,
            'trainable_layer_patterns': None,
            'target_total_ttt_items': TEST_MODE_TTT_ITEMS if TEST_MODE else 200000,
            'logging_steps': 10,
            'dataloader_num_workers': 0,
            'use_torch_compile': False,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': TEST_MODE_INFERENCE_ITEMS if TEST_MODE else 20000,
            'eval_batch_size': 80,
            'num_beams': 4,
            'num_return_sequences': 4,
            'top_k': 50,
            'top_p': 0.95,
            'temperature': 0.0,
            'z_score_filtering_threshold': Z_SCORE_THRESHOLD,
            'min_votes_for_single_pred_filter': MIN_VOTES_SINGLE_PRED,
            'min_votes_for_ambiguous_filter': MIN_VOTES_AMBIGUOUS,
            'use_mixed_precision_inference': True,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Keep disabled for T5Gemma compatibility
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.3,
            'min_batch_size': 1,
            'max_oom_retries': 5,
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
        },
    },
    'local-dummy-model': {
        'general': {
            'model_type': 'seq2seq',
            'airv_enabled': False, # Test 0-shot locally
            'ttt_enabled': True,
            'max_input_length': 512,
            'max_target_length': 256,
            'max_generation_length': 256,
            'enable_token_filtering': True,   # Enable/disable token filtering completely
            'filter_tokens_early': True,     # When token filtering is enabled, filter early for local testing
        },
        'training': {
            'self_ensemble_count': 2,
            'task_group_size': None,
            'model_averaging': True,
            'target_total_ttt_items': 10,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'use_swp': False,
            'swp_scale': 0.0,
            'swp_step_interval': 1,
        },
        'inference': {
            'target_total_inference_items': 10,
            'eval_batch_size': 2,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for dummy model
            'diverse_num_groups': 2,
            'diverse_penalty': 0.5,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.5,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 3,              # Maximum number of OOM retry attempts
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False       # Track and report scores for individual runs
        }
    }
}
