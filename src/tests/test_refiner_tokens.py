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
                    "mode": "span_corruption",
                    "train_prob": 1.0,
                    "budget_fraction": 1.0,
                    "mask_frac_start": 0.5,
                    "mask_frac_end": 0.5,
                    "mean_span_len": 1,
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

        # New SCR-style prompt should include time tag and sentinel tokens
        self.assertIn("diff_t=", prompt)
        self.assertIn("<extra_id_", prompt)
        self.assertIn("toutput1", prompt)
        self.assertEqual(target, "4 1 4 3333 3333 3333 3333")

        from src.modules.refine_utils import compute_refine_flags

        flags = compute_refine_flags([prompt])
        self.assertEqual(flags, [1])

    def test_refine_context_span_corruption_delegates(self):
        from src.modules import inference_worker as iw

        captured = {}

        def fake_span_refine(
            model,
            tokenizer,
            device,
            prompts,
            drafts,
            *,
            settings,
            generation_kwargs,
        ):
            captured["prompts"] = list(prompts)
            captured["drafts"] = list(drafts)
            captured["steps"] = settings.steps
            return [["refined" for _ in row] for row in drafts], None

        original = iw.refine_span_corruption_batch
        iw.refine_span_corruption_batch = fake_span_refine  # type: ignore
        try:
            ctx = iw.RefineContext(
                enabled=True,
                settings=iw.SpanCorruptionRefineSettings(steps=2, top_k=1),
                generation=iw.GenerationConfig(),
                worker_settings={"_refine_banner_emitted": True},
            )
            prompts = ["solve: train input1 0 output1 1. test tinput1 0 toutput1 "]
            drafts = [["1 0 1"]]
            refined, _ = ctx.apply(None, None, None, prompts, drafts, iw.AdaptiveConfig())
            self.assertEqual(refined[0][0], "refined")
            self.assertEqual(captured["prompts"], prompts)
            self.assertEqual(captured["drafts"], drafts)
            self.assertEqual(captured["steps"], 2)
        finally:
            iw.refine_span_corruption_batch = original  # type: ignore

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
