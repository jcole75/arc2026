# Auto-generated from legacy config at commit 9dd01fafb3e77a099e8904e1ff3b1a6efa102b04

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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 200,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0  # Disabled early termination to ensure all ensemble runs complete
            },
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
            'use_dynamic_batching': False if not USE_TPU else False,
            'max_tokens_per_batch': 200000,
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
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0  # Disabled early termination to ensure all ensemble runs complete
            },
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
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Temporarily disabled for debugging empty outputs
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ttrl': {
            'enabled': False,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 4,                 # Number of beams for candidate generation
                'num_return_sequences': 4,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 10,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
            },
            'dpo_training': {
                'enabled': False,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
                'weight_decay': 0.05,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
        },
        'ensembling': {
            'enable_self_ensemble': True,      # Aggregate predictions within model runs
            'enable_model_ensemble': True,     # Aggregate predictions across different models
            'enable_run_tracking': False,      # Track and report scores for individual runs
            'iterative_ensemble_mode': False,  # Iteratively TTT/TTRL/AIRV across self-ensemble runs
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
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0  # Disabled early termination to ensure all ensemble runs complete
            },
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
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Temporarily disabled for debugging empty outputs
            'diverse_num_groups': 2,           # Number of diverse groups (M in paper)
            'diverse_penalty': 0.5,            # Diversity penalty strength (lambda in paper)
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ttrl': {
            'enabled': False,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 4,                 # Number of beams for candidate generation
                'num_return_sequences': 4,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 10,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
            },
            'dpo_training': {
                'enabled': False,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
                'weight_decay': 0.05,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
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
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0  # Disabled early termination to ensure all ensemble runs complete
            },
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
            'use_dynamic_batching': True if not USE_TPU else False,
            'max_tokens_per_batch': 300000,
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 200,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0  # Disabled early termination to ensure all ensemble runs complete
            },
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
            'use_dynamic_batching': False if not USE_TPU else False,
            'max_tokens_per_batch': 200000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ttrl': {
            'enabled': True,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 4,                 # Number of beams for candidate generation
                'num_return_sequences': 4,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': [10,20,40,80,160,320,640],              # Number of samples per task for TTRL training
                'selection_strategy': 'min_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': True,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 2,                # DPO training batch size per device
                'beta': 0.6,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 5,             # Warmup steps for DPO
                'gradient_accumulation_steps': 2, # Gradient accumulation for DPO
                'weight_decay': 0.05,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 200,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0  # Disabled early termination to ensure all ensemble runs complete
            },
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
            'use_dynamic_batching': False if not USE_TPU else False,
            'max_tokens_per_batch': 200000,
            # Diverse beam search settings
            'use_diverse_beam_search': False,  # Disabled for this model (num_beams=1)
            'diverse_num_groups': 2,
            'diverse_penalty': 0.6,
            # GPU OOM handling settings
            'oom_reduction_factor': 0.2,       # Factor to reduce batch size by on OOM
            'min_batch_size': 1,               # Minimum batch size before giving up
            'max_oom_retries': 5,              # Maximum number of OOM retry attempts
        },
        'ttrl': {
            'enabled': True,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 2,                 # Number of beams for candidate generation
                'num_return_sequences': 2,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 4,              # Number of samples per task for TTRL training
                'selection_strategy': 'min_max_diff', # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': True,                # Enable DPO training phase
                'learning_rate': 1e-6,         # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 1,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 20,             # Warmup steps for DPO
                'gradient_accumulation_steps': 16, # Gradient accumulation for DPO
                'weight_decay': 0.05,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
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
            'flash_attention': {
                'enabled': True,  # Enable Flash Attention for memory efficiency and speed
                'require_fp16_bf16': True,  # Require fp16/bf16 precision for Flash Attention
                'fallback_on_error': True,  # Fall back to standard attention if Flash Attention fails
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
            'min_ttt_augmentations': 4 if TEST_MODE else 90,
            'max_ttt_augmentations': 4 if TEST_MODE else 100,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_dynamic_batching': True if not USE_TPU else False,
            'max_tokens_per_batch': 55000,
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
            'flash_attention': {
                'enabled': False,  # Disabled for causal LM models - may need different implementation
                'require_fp16_bf16': True,
                'fallback_on_error': True,
            },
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 200,
                'max_inference_augs_per_task': 200,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 100,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_dynamic_batching': False,
            'max_tokens_per_batch': 20000,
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 50,
                'max_inference_augs_per_task': 25,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 100,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_dynamic_batching': False,
            'max_tokens_per_batch': 50000,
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 290,
                'max_inference_augs_per_task': 116,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 2000,
                'ttt_aug_item_max_multiplier': 1.2,
                'inference_aug_item_max_multiplier': 1.1,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_mixed_precision_inference': False,
            'use_dynamic_batching': False, #True if not USE_TPU else False,
            'max_tokens_per_batch': 40000,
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
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 100,
                'max_inference_augs_per_task': 50,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 0.6,
                'min_total_targets': 500,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
            'use_dynamic_batching': False,
            'max_tokens_per_batch': 100000,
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
        'ttrl': {
            'enabled': True,                    # Enable TTRL (Test-Time Reinforcement Learning) phase
            'beam_search': {
                'num_beams': 8,                 # Number of beams for candidate generation
                'num_return_sequences': 6,      # Number of candidates per input
                'diversity_penalty': 1.0,       # Diversity penalty for diverse beam search
                'num_beam_groups': 2,           # Beam groups for diverse search
                'temperature': 1.2,             # Generation temperature
                
                # Per-task sampling strategy (replaces legacy percentage-based sampling)
                'samples_per_task': 2,              # Number of samples per task for TTRL training
                'selection_strategy': 'max_diff',   # Strategy for selecting candidates: 'max_diff', 'min_diff', 'min_max_diff'
                'diff_method': 'rowwise_char',      # Method for calculating difference: 'rowwise_char', 'wordwise'
                'exclude_when_first_correct': True,  # Exclude items from TTRL training when first generation is correct
            },
            'dpo_training': {
                'enabled': True,                # Enable DPO training phase
                'learning_rate': 1e-6,          # Lower learning rate for DPO fine-tuning
                'num_train_epochs': 1.0,        # Number of DPO training epochs
                'batch_size': 4,                # DPO training batch size per device
                'beta': 0.1,                    # DPO temperature parameter
                'reference_free': False,        # Use reference-free DPO
                'warmup_steps': 50,             # Warmup steps for DPO
                'gradient_accumulation_steps': 2, # Gradient accumulation for DPO
                'weight_decay': 0.0,            # Weight decay for DPO
                'logging_steps': 50,            # Logging frequency for DPO
            },
            'compatibility': {
                'requires_ttt': False,          # TTRL can run independently without TTT
                'run_after_ttt': True,          # Run TTRL after regular TTT phase
                'use_ttt_model': True,          # Use TTT-trained model as starting point
            }
        }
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
            'flash_attention': {
                'enabled': False,  # Disabled for local dummy model
                'require_fp16_bf16': True,
                'fallback_on_error': True,
            },
        },
        'training': {
            'self_ensemble_count': 2,
            'task_group_size': None,
            'model_averaging': True,
            'target_total_ttt_items': 10,
            'add_gradient_noise': False,
            'gradient_noise_scale': 0.001,
            'augmentation_scaling': {
                'max_ttt_augs_per_task': 5,
                'max_inference_augs_per_task': 3,
                'scale_targets_with_tasks': False,
                'target_scaling_factor': 1.0,
                'min_total_targets': 5,
                'ttt_aug_item_max_multiplier': 1.0,
                'inference_aug_item_max_multiplier': 1.0,
                'low_item_threshold': 0 if TEST_MODE else 0
            },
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
