from __future__ import annotations

import bz2
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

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
        is_dropvision_t5gemma2_path,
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
        is_dropvision_t5gemma2_path,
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


def test_dropvision_patch_can_be_disabled_by_env(monkeypatch):
    monkeypatch.setenv("ARC_DISABLE_T5GEMMA2_DROPVISION_PATCH", "true")
    assert not apply_t5gemma2_dropvision_patch("mindware/t5gemma2-1b-1b-custom-numericchars-dropvision")
