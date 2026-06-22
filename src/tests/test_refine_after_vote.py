import json
import os
import tempfile
import unittest


class TestRefineAfterVote(unittest.TestCase):
    def _make_task(self):
        # Build minimal ARC-like task with single train/test example
        return {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[0]]}]}

    def test_refine_after_vote_appends_refined(self):
        from src.modules import inference_worker as iw
        from src.modules import pipeline_orchestrator as po

        # Aggregated predictions with votes: grid [[1]] appears twice, [[2]] once
        aggregated = {"task_001": [[[1]], [[2]], [[1]]]}
        task_data = {"task_001": self._make_task()}

        captured = {}

        class DummyModel:
            def eval(self):
                return self

        def fake_get_model(model_path, rank, *args, **kwargs):
            captured["model_path"] = model_path
            return DummyModel(), None, "cpu"

        def fake_refine_grids(model, tokenizer, device, prompts, grid_candidates, *, settings, generation_kwargs):
            captured["prompts"] = prompts
            captured["candidates"] = grid_candidates
            # Return single refined grid [[9]] per task
            return [[[[9]] for _ in candidates] for candidates in grid_candidates], {"refined_predictions": 1}

        orig_get_model = iw.get_model
        from src.modules import span_corruption_refine as scr

        orig_refine = po.refine_grid_predictions
        iw.get_model = fake_get_model  # type: ignore
        po.refine_grid_predictions = fake_refine_grids  # type: ignore
        try:
            # Run enhancement with masking enabled to exercise the masking path
            rfv = {
                "apply_masking": True,
                "mask_frac_start": 0.5,
                "mask_frac_end": 0.5,
                "top_k": 1,
            }
            before = len(aggregated["task_001"])
            stats = po.refine_after_vote_enhancement(
                aggregated,
                task_data,
                refine_model_path="/kaggle/input/codet5-small",
                top_k=1,
                steps=2,
                rfv_settings=rfv,
            )
            after = len(aggregated["task_001"])
            self.assertEqual(after, before + 1, "Refined grid should be appended")
            self.assertIn("model_path", captured)
            self.assertIsNotNone(stats)
            self.assertEqual(stats.get("refined_predictions"), 1)
        finally:
            iw.get_model = orig_get_model
            po.refine_grid_predictions = orig_refine

    def test_resolve_refine_model_path_prefers_reload(self):
        from src.modules import pipeline_orchestrator as po

        with tempfile.TemporaryDirectory() as tmpd:
            # Create a dummy model indicator file
            with open(os.path.join(tmpd, "config.json"), "w") as f:
                json.dump({"architectures": []}, f)
            # Monkeypatch RELOAD_PATH to point to tmp dir
            old_reload = po.config.RELOAD_PATH
            po.config.RELOAD_PATH = tmpd
            try:
                rfv = {"enabled": True}
                sel = po.resolve_refine_model_path(rfv, default_model_path="/kaggle/input/base-model")
                self.assertEqual(sel, tmpd)
            finally:
                po.config.RELOAD_PATH = old_reload

    def test_select_refine_after_vote_source_prefers_enabled_model(self):
        from src.modules import pipeline_orchestrator as po

        model_paths = ["/kaggle/input/codet5-large", "/kaggle/input/codet5-large-v3"]
        model_settings = {
            "/kaggle/input/codet5-large": {
                "inference": {
                    "refine": {
                        "after_vote": {
                            "enabled": False,
                        }
                    }
                }
            },
            "/kaggle/input/codet5-large-v3": {
                "inference": {
                    "refine": {
                        "after_vote": {
                            "enabled": True,
                            "iterative_steps": 4,
                        }
                    }
                }
            },
        }

        path, rfv = po.select_refine_after_vote_source(model_paths, model_settings)
        self.assertEqual(path, "/kaggle/input/codet5-large-v3")
        self.assertTrue(rfv.get("enabled"))

    def test_refine_during_inference_knob(self):
        from src.modules import pipeline_orchestrator as po

        model_cfg = {
            "training": {
                "refine": {
                    "enabled": True,
                    "iterative_steps": 3,
                }
            },
            "inference": {
                "refine": {
                    "during": {
                        "enabled": False,
                    }
                }
            },
        }

        settings = po.build_inference_settings(model_cfg, "dummy-model", airv_enabled=False)
        self.assertFalse(settings.get("use_refine_predict", True))
        # Flip the knob to ensure override to True works
        model_cfg["inference"]["refine"]["during"]["enabled"] = True
        settings_enabled = po.build_inference_settings(model_cfg, "dummy-model", airv_enabled=False)
        self.assertTrue(settings_enabled.get("use_refine_predict", False))


if __name__ == "__main__":
    unittest.main()
