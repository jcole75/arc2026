import unittest


class TestRefinerTokens(unittest.TestCase):
    def test_training_refine_transformation_tokens(self):
        # Import apply_refine_training and config
        from src import main as main_mod

        model_path = "model_fine_tuned"

        # Force refine to 100% for determinism in test
        try:
            tr = main_mod.MODEL_SETTINGS[model_path]["training"]
            tr.setdefault("refine", {})
            tr["refine"].update(
                {
                    "enabled": True,
                    "train_prob": 1.0,
                    "budget_fraction": 1.0,
                    "mask_frac_start": 0.5,
                    "mask_frac_end": 0.5,
                    "arc_only": True,
                    "mode": "mask",
                }
            )
        except Exception:
            self.skipTest("Model settings not available for codet5-small")

        # Build minimal TTT item (dict schema)
        ttt_items = [
            {
                "prompt": "solve: train input1 111 output1 222. test tinput1 333 toutput1 ",
                "target": "4 1 4 3333 3333 3333 3333",
            }
        ]

        out = main_mod.apply_refine_training(ttt_items, model_path)
        self.assertEqual(len(out), 1)
        item = out[0]
        # Support both dict and tuple output forms
        prompt = item["prompt"] if isinstance(item, dict) else item[0]
        target = item.get("target") if isinstance(item, dict) else item[1]

        # Exact token checks per docs
        self.assertIn(" |||  refine: <<<DRAFT>>> ", prompt)
        self.assertIn(" <<<END_DRAFT>>> final:", prompt)
        self.assertEqual(target, "4 1 4 3333 3333 3333 3333")

        from src.modules.refine_utils import compute_refine_flags

        flags = compute_refine_flags([prompt])
        self.assertEqual(flags, [1])

    def test_training_refine_uncertainty_tokens(self):
        from src import main as main_mod

        model_path = "model_fine_tuned"

        try:
            tr = main_mod.MODEL_SETTINGS[model_path]["training"]
            tr.setdefault("refine", {})
            tr["refine"].update(
                {
                    "enabled": True,
                    "mode": "uncertainty_guided",
                    "train_prob": 1.0,
                    "uncertainty": {
                        "train_mask_frac": 0.4,
                        "windows": (3, 2, 1),
                    },
                }
            )
        except Exception:
            self.skipTest("Model settings not available for codet5-small")

        ttt_items = [
            {
                "prompt": "solve: train input1 111 output1 222. test tinput1 333 toutput1 ",
                "target": "4 1 4 3333 3333 3333 3333",
            }
        ]

        out = main_mod.apply_refine_training(ttt_items, model_path)
        self.assertEqual(len(out), 1)
        item = out[0]
        prompt = item["prompt"] if isinstance(item, dict) else item[0]
        target = item["target"] if isinstance(item, dict) else item[1]

        self.assertIn("refine_answer:", prompt)
        self.assertIn("<extra_id_", prompt)
        self.assertTrue(target.startswith("<extra_id_0>"))
        self.assertIn("<extra_id_", target)

        from src.modules.refine_utils import compute_refine_flags

        flags = compute_refine_flags([prompt])
        self.assertEqual(flags, [1])

    def test_inference_refine_prompt_builder_generic(self):
        # Monkeypatch multipredict_adaptive to capture prompts
        from src.modules import inference_worker as iw

        captured = {}

        def fake_multipredict_adaptive(
            model,
            tokenizer,
            device,
            prompts_for_batch,
            *,
            generation=None,
            adaptive=None,
        ):
            # record and return 1-string per input
            captured["prompts"] = list(prompts_for_batch)
            return [["ok"] for _ in prompts_for_batch]

        # Swap
        orig = iw.multipredict_adaptive
        iw.multipredict_adaptive = fake_multipredict_adaptive  # type: ignore
        try:
            base = ["solve: train x output1 y. test tinput1 z toutput1 "]
            drafts = ["1 2 3"]
            # seq2seq path
            iw.refine_predict_iterative_batch(
                model=None,
                tokenizer=None,
                device=None,
                base_prompts=base,
                drafts=drafts,
                loop=iw.RefineLoopConfig(steps=1),
                generation=iw.GenerationConfig(model_type="seq2seq", is_causal_lm=False),
                adaptive=iw.AdaptiveConfig(),
            )
            self.assertTrue(captured["prompts"][0].endswith(" final:"))
            self.assertIn(" |||  refine: <<<DRAFT>>> ", captured["prompts"][0])

            # causal path
            iw.refine_predict_iterative_batch(
                model=None,
                tokenizer=None,
                device=None,
                base_prompts=base,
                drafts=drafts,
                loop=iw.RefineLoopConfig(steps=1),
                generation=iw.GenerationConfig(model_type="causal_lm", is_causal_lm=True),
                adaptive=iw.AdaptiveConfig(),
            )
            self.assertTrue(captured["prompts"][0].endswith(" final:"))
            self.assertIn(" |||  refine: <<<DRAFT>>> ", captured["prompts"][0])
        finally:
            iw.multipredict_adaptive = orig  # restore

    def test_inference_uncertainty_refine_branch(self):
        from src.modules import inference_worker as iw

        captured = {}

        def fake_refine_grid(model, tokenizer, base_prompt, prev_grid_str, **kwargs):
            captured["prompt"] = base_prompt
            captured["grid"] = prev_grid_str
            row = [int(ch) for ch in prev_grid_str] if prev_grid_str else [0]
            return prev_grid_str, {"grid": [row]}

        original = iw.refine_grid_uncertainty_guided
        iw.refine_grid_uncertainty_guided = fake_refine_grid  # type: ignore
        try:
            prompts = ["solve: train input1 0 output1 1. test tinput1 0 toutput1 "]
            outputs = [["2 1 2 01 01."]]
            worker_settings = {
                "refine_uncertainty": {"percentile": 10.0, "windows": (2, 1)},
                "temperature": 0.0,
                "_refine_banner_emitted": True,
            }
            refined = iw._apply_uncertainty_refine_batch(None, None, prompts, outputs, worker_settings)
            self.assertEqual(len(refined), 1)
            self.assertEqual(len(refined[0]), 1)
            self.assertTrue(refined[0][0].startswith("2 1 2 01"))
            self.assertEqual(captured["grid"], "01")
            stats = worker_settings["refine_uncertainty"].get("_stats")
            self.assertIsNotNone(stats)
            self.assertEqual(stats["processed"], 1)
            self.assertEqual(stats["fallback"], 1)
        finally:
            iw.refine_grid_uncertainty_guided = original  # type: ignore

    def test_generation_config_patch(self):
        from src.modules import inference_worker as iw

        class DummyCfg:
            is_encoder_decoder = True
            num_layers = 6
            num_decoder_layers = 6
            num_heads = 8

        cfg = DummyCfg()
        # Ensure attributes are absent before patching
        self.assertFalse(hasattr(cfg, "num_hidden_layers"))
        self.assertFalse(hasattr(cfg, "encoder_layers"))
        self.assertFalse(hasattr(cfg, "decoder_layers"))
        self.assertFalse(hasattr(cfg, "num_attention_heads"))

        iw._coerce_generation_config(cfg)

        self.assertEqual(cfg.num_hidden_layers, 6)
        self.assertEqual(cfg.encoder_layers, 6)
        self.assertEqual(cfg.decoder_layers, 6)
        self.assertEqual(cfg.num_attention_heads, 8)


if __name__ == "__main__":
    unittest.main()
