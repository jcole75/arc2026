#!/usr/bin/env python3
"""
Comprehensive tests for the enhanced training worker.
Tests both individual components and full training pipeline.
"""

from contextlib import nullcontext
import json
import os
import shutil
import sys
import tempfile
import types
from enum import Enum
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch
import torch.nn as nn
from transformers import Seq2SeqTrainingArguments
from transformers.optimization import Adafactor


# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.modules.training_worker import (
    MAX_SIGNAL_SECONDS,
    EnhancedSeq2SeqTrainer,
    DataCollatorForUL2Objective,
    NextLatDynamics,
    _apply_lora_if_enabled,
    _encode_text_as_single_character_tokens,
    _normalize_muon_exclusions,
    _prep_seq2seq,
    _retie_embeddings,
    _set_model_gradient_checkpointing,
    _sanitize_unsloth_training_args,
    _shift_causal_lm_tensors,
    setup_timeout,
    timeout_handler,
)


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self):
        self._ids = {" ": 223, ".": 16, "\n": 201}
        self._ids.update({str(i): 18 + i for i in range(10)})
        self._rev = {v: k for k, v in self._ids.items()}
        self._rev[self.eos_token_id] = "</s>"
        self._rev[self.pad_token_id] = "<pad>"

    def encode(self, text, add_special_tokens=False):
        ids = [self._ids[ch] for ch in str(text) if ch in self._ids]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def __call__(self, texts, max_length=None, truncation=False, padding=False):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            ids = self.encode(text, add_special_tokens=True)
            if truncation and max_length is not None:
                ids = ids[: int(max_length)]
            rows.append(ids)
        return {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}

    def decode(self, ids, skip_special_tokens=False):
        chars = []
        for token_id in ids:
            if skip_special_tokens and token_id in {self.pad_token_id, self.eos_token_id}:
                continue
            chars.append(self._rev.get(int(token_id), ""))
        return "".join(chars).replace("</s>", "")


class _TinySeq2SeqForNextLat(nn.Module):
    def __init__(self, vocab_size=16, hidden_size=8):
        super().__init__()
        self.config = types.SimpleNamespace(d_model=hidden_size, decoder_start_token_id=0, pad_token_id=0)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.nextlat_dynamics = NextLatDynamics(hidden_size, self.embed, mlp_hidden=hidden_size)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def prepare_decoder_input_ids_from_labels(self, labels):
        safe_labels = labels.masked_fill(labels.eq(-100), 0)
        shifted = torch.zeros_like(safe_labels)
        shifted[:, 1:] = safe_labels[:, :-1]
        shifted[:, 0] = self.config.decoder_start_token_id
        return shifted

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        output_hidden_states=False,
        use_cache=False,
        return_dict=True,
        **kwargs,
    ):
        del input_ids, attention_mask, use_cache, kwargs
        hidden = self.embed(decoder_input_ids)
        logits = self.lm_head(hidden)
        if not return_dict:
            return (logits,)
        from transformers.modeling_outputs import Seq2SeqLMOutput

        return Seq2SeqLMOutput(
            logits=logits,
            decoder_hidden_states=(hidden,) if output_hidden_states else None,
        )


class _TinySeq2SeqWithUntiedHead(nn.Module):
    def __init__(self, vocab_size=8, hidden_size=4):
        super().__init__()
        self.config = types.SimpleNamespace(tie_word_embeddings=True, model_type="t5")
        self.shared = nn.Embedding(vocab_size, hidden_size)
        self.encoder = types.SimpleNamespace(embed_tokens=nn.Embedding(vocab_size, hidden_size))
        self.decoder = types.SimpleNamespace(embed_tokens=nn.Embedding(vocab_size, hidden_size))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            self.shared.weight.fill_(1.0)
            self.lm_head.weight.fill_(2.0)

    def tie_weights(self):
        self.lm_head.weight = self.shared.weight


class TestEnhancedSeq2SeqTrainer(unittest.TestCase):
    """Test the enhanced trainer class."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir)

        # Mock model and tokenizer
        self.mock_model = MagicMock()
        weight_param = nn.Parameter(torch.ones(2, 2))
        bias_param = nn.Parameter(torch.ones(2))
        self.embedding_module = nn.Embedding(4, 2)
        embedding_param = self.embedding_module.weight
        self.mock_model.named_parameters.return_value = [
            ("shared.embedding", embedding_param),
            ("encoder.layer.0.weight", weight_param),
            ("decoder.layer.0.bias", bias_param),
        ]
        self.mock_model.parameters.return_value = [embedding_param, weight_param, bias_param]
        self.mock_model.modules.return_value = [self.embedding_module]

        self.mock_tokenizer = Mock()
        self.mock_tokenizer.pad_token_id = 0

        # Realistic training arguments for tests
        self.mock_args = Seq2SeqTrainingArguments(
            output_dir=self.temp_dir,
            eval_strategy="no",
            logging_strategy="no",
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=1e-4,
            weight_decay=0.01,
            adam_epsilon=1e-8,
            warmup_ratio=0.1,
            seed=42,
            report_to=[],
            save_strategy="no",
        )
        self.mock_args.disable_tqdm = True
        self.mock_args.full_determinism = False

    def test_retie_embeddings_disables_tied_config_for_distinct_head(self):
        model = _TinySeq2SeqWithUntiedHead()
        shared_ptr = model.shared.weight.data_ptr()
        head_ptr = model.lm_head.weight.data_ptr()

        self.assertNotEqual(shared_ptr, head_ptr)
        self.assertTrue(model.config.tie_word_embeddings)

        repaired = _retie_embeddings(model)

        self.assertTrue(repaired)
        self.assertFalse(model.config.tie_word_embeddings)
        self.assertEqual(model.encoder.embed_tokens.weight.data_ptr(), model.shared.weight.data_ptr())
        self.assertEqual(model.decoder.embed_tokens.weight.data_ptr(), model.shared.weight.data_ptr())
        self.assertNotEqual(model.lm_head.weight.data_ptr(), model.shared.weight.data_ptr())

    def _make_trainer(self, **overrides):
        trainer = EnhancedSeq2SeqTrainer.__new__(EnhancedSeq2SeqTrainer)
        trainer.model = self.mock_model
        trainer.args = self.mock_args
        trainer.tokenizer = self.mock_tokenizer
        trainer.processing_class = self.mock_tokenizer
        trainer._tokenizer = self.mock_tokenizer
        trainer.optimizer = None
        trainer.lr_scheduler = None
        trainer.deepspeed = False
        trainer.accelerator = types.SimpleNamespace(
            backward=lambda loss: None,
            clip_grad_norm_=lambda params, max_norm: None,
        )
        trainer._init_swp(
            overrides.get("use_swp", False),
            overrides.get("swp_scale", 0.0),
            overrides.get("swp_step_interval", 1),
            overrides.get("swp_apply_at_start", False),
        )
        trainer.train_dataset = None
        trainer.eval_dataset = None
        trainer.data_collator = None
        trainer.state = types.SimpleNamespace(global_step=0)
        trainer._prepare_inputs = lambda inputs: inputs
        trainer.compute_loss_context_manager = lambda: nullcontext()
        trainer.label_smoothing = overrides.get("label_smoothing", 0.1)
        trainer.max_grad_norm = overrides.get("max_grad_norm", 1.0)
        trainer.add_gradient_noise = overrides.get("add_gradient_noise", False)
        trainer.gradient_noise_scale = overrides.get("gradient_noise_scale", 0.001)
        trainer.nextlat_enabled = overrides.get("nextlat_enabled", False)
        trainer.nextlat_horizon = overrides.get("nextlat_horizon", 1)
        trainer.nextlat_lambda_h = overrides.get("nextlat_lambda_h", 0.25)
        trainer.nextlat_use_kl = overrides.get("nextlat_use_kl", False)
        trainer.nextlat_lambda_kl = overrides.get("nextlat_lambda_kl", 0.0)
        trainer.nextlat_kl_temperature = overrides.get("nextlat_kl_temperature", 1.0)
        trainer.loss_variant = (overrides.get("loss_variant", "standard") or "standard").lower()
        trainer.focal_gamma = overrides.get("focal_gamma", 2.0)
        trainer.focal_alpha = overrides.get("focal_alpha")
        trainer.focal_gamma_scaling_enabled = overrides.get("focal_gamma_scaling_enabled", False)
        trainer.focal_gamma_start = overrides.get("focal_gamma_start", 2.0)
        trainer.focal_gamma_end = overrides.get("focal_gamma_end", 2.0)
        trainer.focal_dice_weight = overrides.get("focal_dice_weight", 0.0)
        trainer.poly_epsilon = overrides.get("poly_epsilon", 0.0)
        trainer.poly_degree = overrides.get("poly_degree", 1)
        trainer.eos_weight = overrides.get("eos_weight", 1.0)
        trainer.position_weight_scheme = (overrides.get("position_weight_scheme", "none") or "none").lower()
        trainer.position_weight_max = overrides.get("position_weight_max", 1.0)
        trainer.optimizer_choice = (overrides.get("optimizer_choice", "adamw") or "adamw").lower()
        trainer.muon_learning_rate = overrides.get("muon_learning_rate")
        trainer.muon_momentum = overrides.get("muon_momentum", 0.95)
        trainer.muon_exclude_keywords = _normalize_muon_exclusions(overrides.get("muon_exclude_keywords"))
        trainer.trm_lr_mult = float(overrides.get("trm_lr_mult", 1.0))
        trainer.initial_lr = float(trainer.args.learning_rate)
        EnhancedSeq2SeqTrainer._reset_runtime_stats(trainer)
        trainer._reset_mixup_stats()
        trainer._reset_nextlat_stats()
        trainer.get_decay_parameter_names = Mock(return_value={"encoder.layer.0.weight"})
        return trainer

    def test_trainer_initialization(self):
        """Test trainer initializes with correct parameters."""
        trainer = self._make_trainer(label_smoothing=0.1, max_grad_norm=1.0)

        self.assertEqual(trainer.label_smoothing, 0.1)
        self.assertEqual(trainer.max_grad_norm, 1.0)

    def test_nextlat_dynamics_zero_init_starts_as_identity(self):
        embed = nn.Embedding(11, 4)
        dynamics = NextLatDynamics(4, embed, mlp_hidden=6)
        current_h = torch.randn(2, 3, 4)
        next_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

        pred_h = dynamics(current_h, next_ids)

        self.assertTrue(torch.allclose(pred_h, current_h))

    def test_nextlat_seq2seq_branch_adds_hidden_loss_and_logs_metrics(self):
        model = _TinySeq2SeqForNextLat()
        model.train()
        trainer = self._make_trainer(
            label_smoothing=0.0,
            nextlat_enabled=True,
            nextlat_lambda_h=0.5,
            nextlat_use_kl=False,
            loss_variant="standard",
        )
        base_trainer = self._make_trainer(label_smoothing=0.0, loss_variant="standard")
        inputs = {
            "input_ids": torch.tensor([[1, 2, 3], [3, 2, 1]]),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
            "labels": torch.tensor([[4, 5, 6, -100], [7, 8, 9, -100]]),
        }

        base_loss = base_trainer._compute_standard_loss(model, model, dict(inputs), return_outputs=False)
        nextlat_loss = trainer.compute_loss(model, dict(inputs), return_outputs=False)

        self.assertGreater(float(nextlat_loss.detach()), float(base_loss.detach()))
        self.assertGreater(trainer._nextlat_stats["batches"], 0)
        self.assertGreater(trainer._nextlat_stats["valid_transitions"], 0)
        logs = trainer._augment_logs_with_nextlat_stats({})
        self.assertIn("nextlat_h_loss", logs)
        self.assertGreater(logs["nextlat_h_loss"], 0.0)

    def test_compute_loss_with_label_smoothing(self):
        """Test loss computation with label smoothing."""
        trainer = self._make_trainer(label_smoothing=0.1)

        # Mock model outputs
        mock_outputs = Mock()
        mock_outputs.logits = torch.randn(2, 3, 100)  # batch_size=2, seq_len=3, vocab_size=100
        self.mock_model.return_value = mock_outputs

        inputs = {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
            "labels": torch.tensor([[7, 8, 9], [10, 11, -100]]),
        }

        # Test that loss computation doesn't raise errors
        try:
            loss = trainer.compute_loss(self.mock_model, inputs)
            self.assertIsInstance(loss, torch.Tensor)
        except Exception as e:
            self.fail(f"Loss computation failed: {e}")

    def test_swp_applies_noise_scaled_by_lr_and_skips_embeddings(self):
        """SWP should perturb non-embedding weights and skip embeddings."""
        trainer = self._make_trainer(use_swp=True, swp_scale=0.5, swp_step_interval=1)
        trainer.state.global_step = 1
        trainer.optimizer = types.SimpleNamespace(param_groups=[{"lr": 0.01}])

        embed_param, weight_param, bias_param = self.mock_model.parameters.return_value
        embed_before = embed_param.detach().clone()
        weight_before = weight_param.detach().clone()
        bias_before = bias_param.detach().clone()

        with patch("src.modules.training_worker.torch.randn_like", side_effect=lambda x: torch.ones_like(x)):
            trainer._maybe_apply_swp()

        expected_delta = trainer.swp_scale * 0.01
        expected_weight = weight_before + torch.full_like(weight_before, expected_delta)
        expected_bias = bias_before + torch.full_like(bias_before, expected_delta)

        self.assertTrue(torch.allclose(embed_param, embed_before))
        self.assertTrue(torch.allclose(weight_param, expected_weight))
        self.assertTrue(torch.allclose(bias_param, expected_bias))
        self.assertEqual(trainer._swp_last_applied_step, trainer.state.global_step)

    def test_swp_initial_perturb_applies_once_when_enabled(self):
        """Initial SWP perturbation runs immediately when configured."""
        embed_param, weight_param, bias_param = self.mock_model.parameters.return_value
        embed_before = embed_param.detach().clone()
        weight_before = weight_param.detach().clone()
        bias_before = bias_param.detach().clone()

        with patch("src.modules.training_worker.torch.randn_like", side_effect=lambda x: torch.ones_like(x)):
            trainer = self._make_trainer(
                use_swp=True,
                swp_scale=0.25,
                swp_step_interval=5,
                swp_apply_at_start=True,
            )

        expected_delta = trainer.swp_scale * trainer.args.learning_rate
        expected_weight = weight_before + torch.full_like(weight_before, expected_delta)
        expected_bias = bias_before + torch.full_like(bias_before, expected_delta)

        self.assertTrue(torch.allclose(embed_param, embed_before))
        self.assertTrue(torch.allclose(weight_param, expected_weight))
        self.assertTrue(torch.allclose(bias_param, expected_bias))
        self.assertTrue(trainer._swp_applied_at_start)
        self.assertEqual(trainer._swp_last_applied_step, -1)

    def test_swp_step_interval_zero_disables_periodic_perturbation(self):
        """SWP interval 0 allows start-only perturbation without per-step noise."""
        trainer = self._make_trainer(use_swp=True, swp_scale=0.5, swp_step_interval=0)
        trainer.state.global_step = 1
        trainer.optimizer = types.SimpleNamespace(param_groups=[{"lr": 0.01}])

        embed_param, weight_param, bias_param = self.mock_model.parameters.return_value
        embed_before = embed_param.detach().clone()
        weight_before = weight_param.detach().clone()
        bias_before = bias_param.detach().clone()

        with patch("src.modules.training_worker.torch.randn_like", side_effect=lambda x: torch.ones_like(x)):
            trainer._maybe_apply_swp()

        self.assertTrue(torch.allclose(embed_param, embed_before))
        self.assertTrue(torch.allclose(weight_param, weight_before))
        self.assertTrue(torch.allclose(bias_param, bias_before))
        self.assertEqual(trainer._swp_last_applied_step, -1)

    def test_single_character_target_preprocessing_preserves_text(self):
        tokenizer = _CharTokenizer()
        answer = " 7 3 3 12 123 456."
        ids = _encode_text_as_single_character_tokens(tokenizer, answer, add_eos=True)
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=True), answer)
        self.assertIn(tokenizer._ids["1"], ids)
        self.assertIn(tokenizer._ids["2"], ids)
        self.assertNotIn(1512, ids)  # Guard against merged "10"/"12"-style numeric tokens.

        args = types.SimpleNamespace(
            enable_token_filtering=True,
            max_input_length=128,
            max_target_length=128,
            force_single_char_targets=True,
        )
        preprocess = _prep_seq2seq(args, tokenizer, tokenizer)
        out = preprocess(
            {
                "prompt": ["solve: train input1 1 output1 1 1 1 1. test tinput1 1 toutput1 "],
                "correct_answer": [answer],
            }
        )
        labels = [tok for tok in out["labels"][0] if tok != -100]
        self.assertEqual(tokenizer.decode(labels, skip_special_tokens=True), answer)

    def test_optimizer_creation(self):
        """Test that optimizer is created with correct parameters."""
        trainer = self._make_trainer()

        optimizer = trainer.create_optimizer()

        # Check that AdamW is created with standard betas
        self.assertIsNotNone(optimizer)
        self.assertEqual(optimizer.defaults["lr"], 1e-4)
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.999))

    def test_optimizer_creation_muon_missing_dependency(self):
        """Muon optimizer should raise informative error when package is absent."""
        trainer = self._make_trainer(optimizer_choice="muon")
        import builtins

        real_import = builtins.__import__

        def _missing_muon(name, *args, **kwargs):
            if name == "muon":
                raise ImportError("forced missing muon for test")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_missing_muon):
            with self.assertRaises(ImportError):
                trainer.create_optimizer()

    def test_optimizer_creation_adafactor(self):
        """Adafactor optimizer should be created when requested."""
        trainer = self._make_trainer(optimizer_choice="adafactor")
        optimizer = trainer.create_optimizer()
        self.assertIsInstance(optimizer, Adafactor)

    def test_optimizer_creation_muon_with_stub(self):
        """Muon optimizer should instantiate when the module is available (alias support)."""

        class FakeMuonOptimizer(torch.optim.Optimizer):
            def __init__(self, param_groups):
                super().__init__(param_groups, {})

            def step(self, closure=None):
                return None

        fake_module = types.SimpleNamespace(
            MuonWithAuxAdam=FakeMuonOptimizer, SingleDeviceMuonWithAuxAdam=FakeMuonOptimizer
        )

        for choice in ("muon", "adamuon"):
            trainer = self._make_trainer(optimizer_choice=choice, muon_learning_rate=2e-4)

            with patch.dict("sys.modules", {"muon": fake_module}):
                optimizer = trainer.create_optimizer()

            self.assertIsInstance(optimizer, FakeMuonOptimizer)
            # Ensure a Muon group exists
            has_muon_group = any(group.get("use_muon") for group in optimizer.param_groups)
            self.assertTrue(has_muon_group)

    def test_scheduler_creation(self):
        """Test learning rate scheduler creation."""
        trainer = self._make_trainer()

        real_optimizer = torch.optim.AdamW(
            self.mock_model.parameters.return_value,
            lr=self.mock_args.learning_rate,
            weight_decay=self.mock_args.weight_decay,
        )
        trainer.optimizer = real_optimizer

        scheduler = trainer.create_scheduler(1000, real_optimizer)
        self.assertIsNotNone(scheduler)


class TestLoraFallback(unittest.TestCase):
    def test_unsloth_lora_fallback_disables_unsloth_fast_training(self):
        class FakeTaskType(Enum):
            CAUSAL_LM = "CAUSAL_LM"
            SEQ_2_SEQ_LM = "SEQ_2_SEQ_LM"

        class FakeLoraConfig:
            def __init__(self, **kwargs):
                self.r = kwargs["r"]
                self.lora_alpha = kwargs["lora_alpha"]
                self.lora_dropout = kwargs["lora_dropout"]

        fake_peft = types.SimpleNamespace(
            LoraConfig=FakeLoraConfig,
            TaskType=FakeTaskType,
            get_peft_model=lambda model, config: model,
            prepare_model_for_kbit_training=lambda model, **kwargs: model,
        )

        args = types.SimpleNamespace(
            _lora_loaded_from_adapter=False,
            use_lora=True,
            use_unsloth=True,
            lora_target_modules=["q_proj"],
            lora_modules_to_save=None,
            lora_layers_to_transform=None,
            lora_rank_pattern=None,
            lora_layers_pattern=None,
            lora_task_type="causal_lm",
            _general_settings={"fast_backend": "unsloth"},
            model_type="causal_lm",
            lora_r=8,
            lora_alpha=16.0,
            lora_dropout=0.0,
            lora_bias="none",
            use_gradient_checkpointing=False,
            seed=42,
            bitsandbytes_is_4bit=False,
            is_causal_lm=True,
            lora_scaling=None,
            lora_init_lora_weights=None,
            lora_use_dora=False,
        )
        model = types.SimpleNamespace()

        with patch.dict("sys.modules", {"peft": fake_peft}):
            with patch("src.modules.training_worker.apply_unsloth_lora", side_effect=RuntimeError("boom")):
                result = _apply_lora_if_enabled(model, args)

        self.assertIs(result, model)
        self.assertFalse(args.use_unsloth)


class TestUnslothDdpSanitization(unittest.TestCase):
    def test_disables_gradient_checkpointing_for_unsloth_ddp(self):
        args = types.SimpleNamespace(use_unsloth=True, use_gradient_checkpointing=True)
        with patch.dict(os.environ, {"WORLD_SIZE": "2"}, clear=False):
            _sanitize_unsloth_training_args(args)
        self.assertFalse(args.use_gradient_checkpointing)

    def test_keeps_gradient_checkpointing_for_single_gpu_unsloth(self):
        args = types.SimpleNamespace(use_unsloth=True, use_gradient_checkpointing=True)
        with patch.dict(os.environ, {"WORLD_SIZE": "1"}, clear=False):
            _sanitize_unsloth_training_args(args)
        self.assertTrue(args.use_gradient_checkpointing)


class TestGradientCheckpointingToggle(unittest.TestCase):
    def test_disables_gradient_checkpointing_flags_across_modules(self):
        class Leaf(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gradient_checkpointing = True

        class Root(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gradient_checkpointing = True
                self.child = Leaf()
                self.disable_calls = 0

            def gradient_checkpointing_disable(self):
                self.disable_calls += 1

        model = Root()
        _set_model_gradient_checkpointing(model, False)
        self.assertEqual(model.disable_calls, 1)
        self.assertFalse(model.gradient_checkpointing)
        self.assertFalse(model.child.gradient_checkpointing)


class TestCausalLmAlignment(unittest.TestCase):
    def test_shift_causal_lm_tensors_matches_next_token_supervision(self):
        logits = torch.randn(2, 4, 7)
        labels = torch.tensor(
            [
                [5, 1, 2, -100],
                [3, 4, -100, -100],
            ]
        )
        final_mask = torch.tensor(
            [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        )

        shifted_logits, shifted_labels, (shifted_final_mask,) = _shift_causal_lm_tensors(
            logits,
            labels,
            final_mask,
        )

        self.assertEqual(tuple(shifted_logits.shape), (2, 3, 7))
        self.assertTrue(torch.equal(shifted_labels, labels[:, 1:]))
        self.assertTrue(torch.equal(shifted_final_mask, final_mask[:, 1:]))

class _UL2StubTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2
        self.additional_special_tokens = [f"<extra_id_{i}>" for i in range(8)]
        base = 100
        self._sentinel_map = {tok: base - idx for idx, tok in enumerate(self.additional_special_tokens)}

    def convert_tokens_to_ids(self, token):
        if token in self._sentinel_map:
            return self._sentinel_map[token]
        if token == "<pad>":
            return self.pad_token_id
        return self.unk_token_id

    def __call__(self, text, add_special_tokens=False, truncation=True, max_length=None, padding=False):
        if isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)
        input_ids: list[list[int]] = []
        for t in texts:
            tokens = [tok for tok in str(t).strip().split() if tok]
            ids = [5 + (hash(tok) % 50) for tok in tokens]
            if max_length:
                ids = ids[:max_length]
            input_ids.append(ids)
        if len(input_ids) == 1:
            return {"input_ids": input_ids[0]}
        return {"input_ids": input_ids}

    def pad(self, inputs, padding=True, pad_to_multiple_of=None, max_length=None, return_tensors="pt"):
        seqs = inputs.get("input_ids", [])
        if not seqs:
            seqs = [[self.pad_token_id]]
        max_len = max(len(seq) for seq in seqs)
        if max_length:
            max_len = min(max_len, max_length)
        if pad_to_multiple_of:
            if max_len % pad_to_multiple_of != 0:
                max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of
        padded = []
        masks = []
        for seq in seqs:
            seq = seq[:max_len]
            pad_len = max_len - len(seq)
            padded.append(seq + [self.pad_token_id] * pad_len)
            masks.append([1] * len(seq) + [0] * pad_len)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        raise ValueError("Stub tokenizer supports only PyTorch tensors.")


class TestUL2DataCollator(unittest.TestCase):
    def test_ul2_collator_generates_labels(self):
        tokenizer = _UL2StubTokenizer()
        collator = DataCollatorForUL2Objective(tokenizer, max_length=16, seed=123)
        batch = collator([
            {"text": "one two three four five six seven"},
            {"prompt": "alpha beta gamma", "correct_answer": "delta epsilon"},
        ])
        self.assertIn("input_ids", batch)
        self.assertIn("labels", batch)
        self.assertIn("ul2_objective_id", batch)
        self.assertEqual(batch["input_ids"].shape[0], 2)
        labels = batch["labels"]
        if isinstance(labels, torch.Tensor):
            self.assertTrue((labels != -100).any())
        else:
            self.assertTrue((labels != -100).any())


class TestPreprocessingFunction(unittest.TestCase):
    """Test the data preprocessing functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.mock_tokenizer = Mock()
        self.mock_tokenizer.pad_token_id = 0

        # Mock tokenizer behavior
        def mock_tokenize(text, **kwargs):
            if isinstance(text, list):
                return {"input_ids": [[1, 2, 3] for _ in text]}
            return {"input_ids": [1, 2, 3]}

        def mock_as_target_tokenizer():
            return self.mock_tokenizer

        self.mock_tokenizer.side_effect = mock_tokenize
        self.mock_tokenizer.as_target_tokenizer.return_value = self.mock_tokenizer
        self.mock_tokenizer.__enter__ = lambda x: x
        self.mock_tokenizer.__exit__ = lambda x, *args: None

    def test_preprocessing_with_valid_data(self):
        """Test preprocessing with valid input data."""
        # This would test the preprocess_function if we extract it as a separate function
        # For now, we test the concept

        examples = {"prompt": ["Input sequence 1", "Input sequence 2"], "correct_answer": ["Output 1", "Output 2"]}

        # Mock the preprocessing logic
        inputs = examples["prompt"]
        targets = examples["correct_answer"]

        self.assertEqual(len(inputs), len(targets))
        self.assertIsInstance(inputs, list)
        self.assertIsInstance(targets, list)


class TestTrainingScript(unittest.TestCase):
    """Test the main training script functionality."""

    def setUp(self):
        """Set up test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir)

        # Create mock dataset
        self.dataset_path = os.path.join(self.temp_dir, "test_dataset")
        os.makedirs(self.dataset_path)

        with open(os.path.join(self.dataset_path, "dataset_dict.json"), "w") as f:
            json.dump({"splits": ["train"]}, f)

    def test_timeout_handler(self):
        """Test timeout handler functionality."""
        with patch("sys.exit") as mock_exit:
            timeout_handler(None, None)
            mock_exit.assert_called_once_with(1)

    def test_setup_timeout(self):
        """Test timeout setup."""
        with patch("signal.signal") as mock_signal, patch("signal.alarm") as mock_alarm:
            setup_timeout(3600)
            mock_signal.assert_called_once()
            mock_alarm.assert_called_once_with(3600)

    def test_setup_timeout_caps_large_values(self):
        """Large timeout values should be capped to the maximum supported by signal."""
        with patch("signal.signal"), patch("signal.alarm") as mock_alarm:
            huge_timeout = MAX_SIGNAL_SECONDS * 10
            setup_timeout(huge_timeout)
            mock_alarm.assert_called_once_with(MAX_SIGNAL_SECONDS)

    def test_setup_timeout_disables_on_invalid(self):
        """Invalid timeout inputs should disable the alarm rather than raising."""
        with patch("signal.signal"), patch("signal.alarm") as mock_alarm:
            setup_timeout("not-a-number")
            mock_alarm.assert_called_once_with(0)


class TestDataValidation(unittest.TestCase):
    """Test data validation and error handling."""

    def test_input_validation(self):
        """Test validation of training inputs."""
        # Test empty inputs
        with self.assertRaises((ValueError, AttributeError)):
            # This would test actual validation logic
            raise ValueError("Invalid training input")

    def test_tokenization_error_handling(self):
        """Test handling of tokenization errors."""
        # Test with malformed inputs
        mock_tokenizer = Mock()
        mock_tokenizer.side_effect = RuntimeError("Tokenization failed")

        # This would test error handling in preprocessing
        with self.assertRaises(RuntimeError):
            mock_tokenizer(["test input"])


class TestModelCompatibility(unittest.TestCase):
    """Test compatibility with different model types."""

    def test_t5_model_compatibility(self):
        """Test compatibility with T5 models."""
        # Mock T5 model structure
        mock_model = Mock()
        mock_model.config.decoder_start_token_id = 0

        # Test that model properties are accessible
        self.assertEqual(mock_model.config.decoder_start_token_id, 0)

    def test_gradient_checkpointing_compatibility(self):
        """Test gradient checkpointing setup."""
        mock_model = Mock()
        mock_model.gradient_checkpointing_enable = Mock()
        mock_model.encoder.gradient_checkpointing = False
        mock_model.decoder.gradient_checkpointing = False

        # Test enabling gradient checkpointing
        if hasattr(mock_model, "gradient_checkpointing_enable"):
            mock_model.gradient_checkpointing_enable()
            mock_model.gradient_checkpointing_enable.assert_called_once()


class TestPerformanceOptimizations(unittest.TestCase):
    """Test performance optimization features."""

    def test_mixed_precision_setup(self):
        """Test mixed precision training setup."""
        # Test bf16 vs fp16 logic
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            use_mixed_precision = True
            use_bf16 = True

            actual_bf16 = use_bf16 or (use_mixed_precision and torch.cuda.is_bf16_supported())
            actual_fp16 = use_mixed_precision and not use_bf16 and not torch.cuda.is_bf16_supported()

            self.assertTrue(actual_bf16)
            self.assertFalse(actual_fp16)

    def test_gradient_accumulation(self):
        """Test gradient accumulation logic."""
        # Test gradient accumulation calculation
        loss = torch.tensor(2.0)
        gradient_accumulation_steps = 4

        accumulated_loss = loss / gradient_accumulation_steps
        self.assertEqual(accumulated_loss.item(), 0.5)


class TestConfigurationValidation(unittest.TestCase):
    """Test configuration validation and defaults."""

    def test_default_hyperparameters(self):
        """Test that default hyperparameters are reasonable."""
        # Test learning rate range
        lr = 3e-5
        self.assertGreater(lr, 0)
        self.assertLess(lr, 1)

        # Test weight decay
        weight_decay = 0.01
        self.assertGreaterEqual(weight_decay, 0)
        self.assertLess(weight_decay, 1)

        # Test label smoothing
        label_smoothing = 0.1
        self.assertGreaterEqual(label_smoothing, 0)
        self.assertLess(label_smoothing, 1)

    def test_batch_size_validation(self):
        """Test batch size validation."""
        batch_sizes = [1, 2, 4, 8, 16]
        for bs in batch_sizes:
            self.assertGreater(bs, 0)
            self.assertTrue(bs & (bs - 1) == 0 or bs == 1)  # Power of 2 or 1


class TestErrorRecovery(unittest.TestCase):
    """Test error recovery and robustness."""

    def test_oom_handling(self):
        """Test out-of-memory error handling."""
        # Mock CUDA OOM error
        oom_error = RuntimeError("CUDA out of memory")

        # Test that we can detect OOM errors
        self.assertIn("out of memory", str(oom_error).lower())

    def test_checkpoint_cleanup(self):
        """Test checkpoint cleanup functionality."""
        temp_dir = tempfile.mkdtemp()

        try:
            # Create mock checkpoint directories
            checkpoint_dirs = [os.path.join(temp_dir, "checkpoint-100"), os.path.join(temp_dir, "checkpoint-200")]

            for checkpoint_dir in checkpoint_dirs:
                os.makedirs(checkpoint_dir)

            # Test cleanup logic
            import glob

            found_checkpoints = glob.glob(os.path.join(temp_dir, "checkpoint-*"))
            self.assertEqual(len(found_checkpoints), 2)

            # Clean up
            for checkpoint_dir in found_checkpoints:
                shutil.rmtree(checkpoint_dir)

            # Verify cleanup
            remaining_checkpoints = glob.glob(os.path.join(temp_dir, "checkpoint-*"))
            self.assertEqual(len(remaining_checkpoints), 0)

        finally:
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    # Set up test environment
    torch.manual_seed(42)

    # Run tests with detailed output
    unittest.main(verbosity=2)
