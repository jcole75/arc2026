from __future__ import annotations

import bz2
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import src.modules.nvarc_notebook_runner as nvarc_runner
    from src.modules.pipeline_orchestrator import (
        _prepare_task_group_schedule,
        _prepare_task_groups,
        _resolve_ttt_and_inference_targets,
    )
    from src.modules.t5gemma_dropvision import (
        apply_t5gemma2_dropvision_patch,
        configure_t5gemma2_dropvision_config,
        finalize_t5gemma2_dropvision_model,
        is_dropvision_t5gemma2_path,
        sanitize_t5gemma2_dropvision_config_dict,
        t5gemma2_lora_adapter_namespace_for_model,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import src.modules.nvarc_notebook_runner as nvarc_runner  # type: ignore
    from src.modules.pipeline_orchestrator import (  # type: ignore
        _prepare_task_group_schedule,
        _prepare_task_groups,
        _resolve_ttt_and_inference_targets,
    )
    from src.modules.t5gemma_dropvision import (  # type: ignore
        apply_t5gemma2_dropvision_patch,
        configure_t5gemma2_dropvision_config,
        finalize_t5gemma2_dropvision_model,
        is_dropvision_t5gemma2_path,
        sanitize_t5gemma2_dropvision_config_dict,
        t5gemma2_lora_adapter_namespace_for_model,
    )


def test_group_itemized_test_items_keeps_siblings_in_same_ttt_scope():
    groups, total = _prepare_task_groups(
        ["abc_0", "abc_1", "def_0", "ghi_0", "ghi_1"],
        1,
        group_itemized_test_items=True,
    )

    assert total == 5
    assert groups == [["abc_0", "abc_1"], ["def_0"], ["ghi_0", "ghi_1"]]


def test_group_schedule_processes_all_parent_groups_with_single_ensemble_run():
    groups, total = _prepare_task_groups(
        [
            "16b78196_0",
            "16de56c4_0",
            "16de56c4_1",
            "221dfab4_0",
            "221dfab4_1",
            "247ef758_0",
            "247ef758_1",
        ],
        1,
        group_itemized_test_items=True,
    )

    assert total == 7
    assert groups == [
        ["16b78196_0"],
        ["16de56c4_0", "16de56c4_1"],
        ["221dfab4_0", "221dfab4_1"],
        ["247ef758_0", "247ef758_1"],
    ]
    assert _prepare_task_group_schedule(groups, 1) == [0, 1, 2, 3]


def test_seq2seq_decode_preserves_itemized_sibling_keys(tmp_path):
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(
        json.dumps(
            {
                "parent_0": {"train": [], "test": [{"input": [[0]]}]},
                "parent_1": {"train": [], "test": [{"input": [[1]]}]},
            }
        )
    )
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    for key, value in {"parent_0_0": [[2]], "parent_1_0": [[3]]}.items():
        with bz2.BZ2File(output_dir / key, "wb") as fh:
            pickle.dump([value], fh)

    class FakeDataset:
        def __init__(self, keys):
            self.keys = list(keys)

        @classmethod
        def from_file(cls, path, keys=None):
            payload = json.loads(Path(path).read_text())
            selected = list(payload.keys()) if keys is None else list(keys)
            split_keys = [f"{key}_0" for key in selected]
            return cls(split_keys)

        def split_multi_replies(self):
            return self

    class FakeDecoder:
        def __init__(self, dataset, n_guesses):
            self.dataset = dataset
            self.n_guesses = n_guesses
            self.decoded_results = {}

        def load_decoded_results(self, store, run_name=""):
            for path in Path(store).iterdir():
                if not path.is_file():
                    continue
                with bz2.BZ2File(path, "rb") as fh:
                    outputs = pickle.load(fh)
                base_key = path.name.split(".")[0]
                self.decoded_results[base_key] = {
                    f"{path.name}{run_name}.out{i}": sample for i, sample in enumerate(outputs)
                }

        def run_selection_algo(self, selection_algorithm=None):
            return {
                key: list(samples.values())
                for key, samples in self.decoded_results.items()
            }

    raw_pred, metrics = nvarc_runner._decode_output_dir(
        arc_loader=SimpleNamespace(ArcDataset=FakeDataset),
        arc_decoder=SimpleNamespace(ArcDecoder=FakeDecoder),
        output_dir=output_dir,
        subset_path=subset_path,
        selected_keys=["parent_0", "parent_1"],
        settings={"inference": {"nvarc_notebook_num_guesses": 2}},
        result_key_map={"parent_0_0": "parent_0", "parent_1_0": "parent_1"},
    )

    assert sorted(raw_pred) == ["parent_0", "parent_1"]
    assert metrics["normalized_result_keys"] == ["parent_0", "parent_1"]


def test_plain_task_grouping_keeps_existing_item_local_behavior_when_disabled():
    groups, total = _prepare_task_groups(
        ["abc_0", "abc_1", "def_0"],
        1,
        group_itemized_test_items=False,
    )

    assert total == 3
    assert groups == [["abc_0"], ["abc_1"], ["def_0"]]


def test_per_test_item_inference_target_multiplies_current_group_keys():
    settings = {
        "training": {"target_total_ttt_items": 500},
        "inference": {
            "target_total_inference_items": 0,
            "target_inference_items_per_test_item": 50,
        },
    }

    mc = SimpleNamespace(
        ttt_enabled=True,
        settings=settings,
        get=lambda name, section=None, default=None: settings.get(section or "", {}).get(name, default),
    )

    target_ttt, target_inf = _resolve_ttt_and_inference_targets(
        mc,
        ["abc_0", "abc_1", "def_0"],
        airv_enabled_for_run=True,
    )

    assert target_ttt == 500
    assert target_inf == 150


def test_dropvision_detection_uses_export_metadata(tmp_path):
    model_dir = tmp_path / "t5gemma2-dropvision"
    model_dir.mkdir()
    (model_dir / "nvarc_export_metadata.json").write_text(
        json.dumps({"vision_tower_dropped": True}) + "\n"
    )

    assert is_dropvision_t5gemma2_path(model_dir)


def test_dropvision_detection_can_be_forced_for_t5gemma2_path(monkeypatch, tmp_path):
    model_dir = tmp_path / "t5gemma2-adapter-runtime"
    model_dir.mkdir()
    monkeypatch.setenv("ARC_FORCE_T5GEMMA2_DROPVISION_PATCH", "1")

    assert is_dropvision_t5gemma2_path(model_dir)


def test_dropvision_patch_adds_vision_missing_key_filters(monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.t5gemma2")

    model_dir = tmp_path / "t5gemma2-adapter-runtime"
    model_dir.mkdir()
    monkeypatch.setenv("ARC_FORCE_T5GEMMA2_DROPVISION_PATCH", "1")

    assert apply_t5gemma2_dropvision_patch(model_dir)

    from transformers.models.t5gemma2 import modeling_t5gemma2 as modeling

    patterns = getattr(modeling.T5Gemma2ForConditionalGeneration, "_keys_to_ignore_on_load_missing", None) or []
    assert any("vision_tower" in pattern for pattern in patterns)
    assert any("multi_modal_projector" in pattern for pattern in patterns)


def test_finalize_dropvision_model_strips_vision_modules_and_disables_tying():
    encoder = SimpleNamespace(vision_tower=object(), multi_modal_projector=object())
    config = SimpleNamespace(
        tie_word_embeddings=True,
        encoder=SimpleNamespace(tie_word_embeddings=True),
        decoder=SimpleNamespace(tie_word_embeddings=True),
    )
    model = SimpleNamespace(model=SimpleNamespace(encoder=encoder), config=config)

    assert finalize_t5gemma2_dropvision_model(model)
    assert encoder.vision_tower is None
    assert encoder.multi_modal_projector is None
    assert config.tie_word_embeddings is False
    assert config.encoder.tie_word_embeddings is False
    assert config.decoder.tie_word_embeddings is False


def test_dropvision_config_disables_invalid_weight_tying():
    config = SimpleNamespace(
        model_type="t5gemma2",
        tie_word_embeddings=True,
        encoder=SimpleNamespace(tie_word_embeddings=True),
        decoder=SimpleNamespace(tie_word_embeddings=True),
    )

    assert configure_t5gemma2_dropvision_config(config)
    assert config.tie_word_embeddings is False
    assert config.encoder.tie_word_embeddings is False
    assert config.decoder.tie_word_embeddings is False
    assert config.arc_dropvision_text_only is True


def test_dropvision_config_dict_sanitizer_preserves_nested_vision_config_for_attn_setter():
    config = {
        "model_type": "t5gemma2",
        "tie_word_embeddings": True,
        "encoder": {
            "model_type": "t5gemma2_encoder",
            "tie_word_embeddings": True,
            "vision_config": {"model_type": "siglip_vision_model", "num_hidden_layers": 27},
            "text_config": {"model_type": "t5gemma2_text", "tie_word_embeddings": True},
        },
        "decoder": {"model_type": "t5gemma2_decoder", "tie_word_embeddings": True},
    }
    original_vision_config = config["encoder"]["vision_config"]

    assert sanitize_t5gemma2_dropvision_config_dict(config)
    assert config["arc_dropvision_text_only"] is True
    assert config["tie_word_embeddings"] is False
    assert config["encoder"]["vision_config"] is original_vision_config
    assert config["encoder"]["arc_dropvision_text_only"] is True
    assert config["encoder"]["tie_word_embeddings"] is False
    assert config["encoder"]["text_config"]["tie_word_embeddings"] is False
    assert config["decoder"]["tie_word_embeddings"] is False


def test_dropvision_patch_can_be_disabled_by_env(monkeypatch):
    monkeypatch.setenv("ARC_DISABLE_T5GEMMA2_DROPVISION_PATCH", "true")
    assert not apply_t5gemma2_dropvision_patch("mindware/t5gemma2-1b-1b-custom-numericchars-dropvision")


def test_t5gemma2_giotto_notebook_preserves_text_model_lora_namespace():
    from scripts import create_t5gemma2_submission_notebook as notebook

    assert '"ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE": "0"' in notebook.USER_CONFIG_CELL
    assert "preserving keys" in notebook.MODEL_RESOLVE_CELL
    assert 'os.environ.get("ARC_T5GEMMA2_REWRITE_ENCODER_LORA_NAMESPACE", "0")' in notebook.MODEL_RESOLVE_CELL
    assert '("T5GEMMA2_1B_GIOTTO_TTT_MAX_SUPPORT_PAIRS", "T5GEMMA2_1B_TTT_MAX_SUPPORT_PAIRS")' in notebook.USER_CONFIG_CELL


def test_t5gemma2_lora_namespace_rewrites_temp_copy_for_direct_encoder_model(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}))
    safetensors_torch.save_file(
        {
            "base_model.model.model.encoder.text_model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.ones(1, 1),
            "base_model.model.model.decoder.layers.0.self_attn.q_proj.lora_A.default.weight": torch.ones(1, 1),
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )

    class DirectEncoderModel:
        def named_modules(self):
            yield "model.encoder.layers.0.self_attn.q_proj", object()
            yield "model.decoder.layers.0.self_attn.q_proj", object()

    with t5gemma2_lora_adapter_namespace_for_model(DirectEncoderModel(), adapter_dir) as load_path:
        assert Path(str(load_path)) != adapter_dir
        rewritten = safetensors_torch.load_file(str(Path(str(load_path)) / "adapter_model.safetensors"))
        assert "base_model.model.model.encoder.layers.0.self_attn.q_proj.lora_A.default.weight" in rewritten
        assert "base_model.model.model.encoder.text_model.layers.0.self_attn.q_proj.lora_A.default.weight" not in rewritten
        assert "base_model.model.model.decoder.layers.0.self_attn.q_proj.lora_A.default.weight" in rewritten

    original = safetensors_torch.load_file(str(adapter_dir / "adapter_model.safetensors"))
    assert "base_model.model.model.encoder.text_model.layers.0.self_attn.q_proj.lora_A.default.weight" in original


def test_t5gemma2_lora_namespace_keeps_matching_text_encoder_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    safetensors_torch.save_file(
        {
            "base_model.model.model.encoder.text_model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.ones(1, 1),
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )

    class TextEncoderModel:
        def named_modules(self):
            yield "model.encoder.text_model.layers.0.self_attn.q_proj", object()

    with t5gemma2_lora_adapter_namespace_for_model(TextEncoderModel(), adapter_dir) as load_path:
        assert Path(str(load_path)) == adapter_dir
