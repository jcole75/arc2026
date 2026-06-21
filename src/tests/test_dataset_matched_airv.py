from __future__ import annotations

import copy
import json


def _toy_task() -> dict:
    return {
        "train": [
            {"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]},
            {"input": [[2, 2], [0, 0]], "output": [[0, 0], [2, 2]]},
        ],
        "test": [{"input": [[0, 2], [2, 0]]}],
    }


def test_zero_support_and_matched_airv_replays_ttt_specs(monkeypatch):
    from src.modules import augmentation_framework
    from src.modules import config
    from src.modules import dataset_generator

    aug_config = copy.deepcopy(config.AUGMENTATION_CONFIG)
    for aug in aug_config.values():
        if isinstance(aug, dict):
            aug["enabled"] = False
    aug_config["geometric_color"] = {
        "enabled": True,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": True,
        "weight": 1.0,
    }
    monkeypatch.setattr(config, "AUGMENTATION_CONFIG", aug_config)
    monkeypatch.setattr(augmentation_framework, "AUGMENTATION_CONFIG", aug_config)

    model_path = "matched-airv-test-model"
    monkeypatch.setitem(
        config.MODEL_SETTINGS,
        model_path,
        {
            "general": {"prompt_format": "digits_holdout"},
            "training": {"max_support_pairs": 0, "deduplicate_ttt_keys": True},
            "inference": {
                "max_support_pairs": 0,
                "match_ttt_augmentations": True,
                "match_ttt_augmentations_fallback": "none",
            },
        },
    )

    ttt_items, inference_data, _stats = dataset_generator.make_datasets(
        {"task_a": _toy_task()},
        ["task_a"],
        target_ttt=8,
        target_inference=4,
        model_path=model_path,
        airv_enabled_for_model=True,
        enable_token_filtering=False,
    )

    assert ttt_items
    assert all(item["prompt_task"]["train"] == [] for item in ttt_items)

    replayed = inference_data["task_a"]
    assert len(replayed["tasks"]) == 4
    assert all(task["train"] == [] for task in replayed["tasks"])

    ttt_signatures = {
        dataset_generator._augmentation_replay_signature(spec)
        for item in ttt_items
        for spec in dataset_generator._collect_replayable_augmentation_specs(item["augmentation"])
    }
    ttt_signatures.discard(None)
    inference_signatures = {
        dataset_generator._augmentation_replay_signature(dec)
        for dec in replayed["decs"]
    }
    inference_signatures.discard(None)

    assert inference_signatures
    assert inference_signatures <= ttt_signatures


def test_matched_airv_strict_mode_does_not_invent_augmentations_without_ttt(monkeypatch):
    from src.modules import config
    from src.modules import dataset_generator

    model_path = "matched-airv-no-ttt-test-model"
    monkeypatch.setitem(
        config.MODEL_SETTINGS,
        model_path,
        {
            "general": {"prompt_format": "digits_holdout"},
            "inference": {
                "match_ttt_augmentations": True,
                "match_ttt_augmentations_fallback": "none",
            },
        },
    )

    ttt_items, inference_data, _stats = dataset_generator.make_datasets(
        {"task_a": _toy_task()},
        ["task_a"],
        target_ttt=0,
        target_inference=4,
        model_path=model_path,
        airv_enabled_for_model=True,
        enable_token_filtering=False,
    )

    assert ttt_items == []
    assert inference_data["task_a"]["tasks"] == []
    assert inference_data["task_a"]["decs"] == []


def test_matched_airv_reuses_challenge_specs_for_itemized_sibling_keys(monkeypatch, capsys):
    from src.modules import augmentation_framework
    from src.modules import config
    from src.modules import dataset_generator

    aug_config = copy.deepcopy(config.AUGMENTATION_CONFIG)
    for aug in aug_config.values():
        if isinstance(aug, dict):
            aug["enabled"] = False
    aug_config["geometric_color"] = {
        "enabled": True,
        "reversible": True,
        "use_for_ttt": True,
        "use_for_inference": True,
        "weight": 1.0,
    }
    monkeypatch.setattr(config, "AUGMENTATION_CONFIG", aug_config)
    monkeypatch.setattr(augmentation_framework, "AUGMENTATION_CONFIG", aug_config)

    model_path = "matched-airv-itemized-sibling-test-model"
    monkeypatch.setitem(
        config.MODEL_SETTINGS,
        model_path,
        {
            "general": {"prompt_format": "digits_holdout"},
            "training": {"deduplicate_ttt_keys": True},
            "inference": {
                "match_ttt_augmentations": True,
                "match_ttt_augmentations_fallback": "none",
            },
        },
    )

    task0 = _toy_task()
    task1 = copy.deepcopy(_toy_task())
    task1["test"] = [{"input": [[2, 0], [0, 2]]}]

    _ttt_items, inference_data, _stats = dataset_generator.make_datasets(
        {"task_a_0": task0, "task_a_1": task1},
        ["task_a_0", "task_a_1"],
        target_ttt=8,
        target_inference=4,
        model_path=model_path,
        airv_enabled_for_model=True,
        enable_token_filtering=False,
    )

    assert len(inference_data["task_a_0"]["tasks"]) == 2
    assert len(inference_data["task_a_1"]["tasks"]) == 2
    assert all(dec.get("matched_ttt_replay") for dec in inference_data["task_a_1"]["decs"])

    log_output = capsys.readouterr().out
    assert "covered 2/2 inference item(s)" in log_output
    assert "representative item key(s)=1" in log_output
    assert "parent-inherited item key(s)=1" in log_output
    assert "direct task key" not in log_output
    assert "sibling-covered" not in log_output


def test_matched_airv_decoder_color_map_survives_json_serialization():
    from src.modules import dataset_generator
    from src.modules.transformations import apply_decoder_description

    spec = {
        "type": "geometric_color",
        "geom_name": "identity",
        "colmap_inv": {4: 1, 7: 2},
    }
    task = {
        "train": [{"input": [[1, 2]], "output": [[2, 1]]}],
        "test": [{"input": [[1, 2]]}],
    }

    _tasks, decs, stats = dataset_generator._build_matched_ttt_inference_augs(
        "task_a",
        task,
        [json.loads(json.dumps(spec))],
        1,
    )

    assert stats["successful"] == 1
    assert decs[0]["colmap_inv"] == {4: 1, 7: 2}
    assert apply_decoder_description([[4, 7]], json.loads(json.dumps(decs[0]))) == [[1, 2]]


def test_color_row_support_policy_summarizes_without_using_test_pair():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {"input": [[1, 2], [2, 3]], "output": [[4, 5]]},
            {"input": [[6, 6], [7, 8]], "output": [[8, 7], [6, 6]]},
        ],
        "test": [{"input": [[9, 9]], "output": [[0, 0]]}],
    }

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="color_row",
    )

    assert dropped == 0
    assert info["mode"] == "color_row"
    assert reduced["train"] == [
        {"input": [[1, 2, 3]], "output": [[4, 5]]},
        {"input": [[6, 7, 8]], "output": [[8, 7, 6]]},
    ]
    assert reduced["test"] == prompt_task["test"]
    assert [0] not in [example["output"][0] for example in reduced["train"]]


def test_half_both_support_policy_builds_valid_vertical_halves():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {
                "input": [[1, 2, 3], [4, 5, 6]],
                "output": [[7, 8, 9], [0, 1, 2]],
            }
        ],
        "test": [{"input": [[1]]}],
    }

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="half_both",
    )

    assert dropped == 0
    assert info["final_examples"] == 2
    assert reduced["train"] == [
        {"input": [[1, 2], [4, 5]], "output": [[7, 8], [0, 1]]},
        {"input": [[2, 3], [5, 6]], "output": [[8, 9], [1, 2]]},
    ]


def test_support1_half_only_keeps_one_half_of_one_support_pair():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {
                "input": [[1, 2, 3], [4, 5, 6]],
                "output": [[7, 8, 9], [0, 1, 2]],
            },
            {
                "input": [[3, 3, 3], [4, 4, 4]],
                "output": [[5, 5, 5], [6, 6, 6]],
            },
        ],
        "test": [{"input": [[9]], "output": [[0]]}],
    }

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="half_both_one_support",
        support_selector={"task_key": "task_a", "augmentation_index": 0},
    )

    assert dropped == 0
    assert info["mode"] == "support1_half"
    assert info["effective_mode"] == "support1_half"
    assert info["source_examples"] == 2
    assert info["final_examples"] == 1
    assert reduced["train"] in [
        [{"input": [[1, 2], [4, 5]], "output": [[7, 8], [0, 1]]}],
        [{"input": [[2, 3], [5, 6]], "output": [[8, 9], [1, 2]]}],
    ]
    assert all(example["output"] != [[0]] for example in reduced["train"])


def test_support1_half_left_is_explicit_single_left_half():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {
                "input": [[1, 2, 3], [4, 5, 6]],
                "output": [[7, 8, 9], [0, 1, 2]],
            },
            {
                "input": [[3, 3, 3], [4, 4, 4]],
                "output": [[5, 5, 5], [6, 6, 6]],
            },
        ],
        "test": [{"input": [[9]], "output": [[0]]}],
    }

    reduced, _dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="support1_half_left",
    )

    assert info["mode"] == "support1_half_left"
    assert info["effective_mode"] == "support1_half_left"
    assert info["final_examples"] == 1
    assert reduced["train"] == [
        {"input": [[1, 2], [4, 5]], "output": [[7, 8], [0, 1]]},
    ]


def test_support1_random_half_keeps_one_contiguous_row_or_column_window():
    from src.modules import dataset_generator

    input_grid = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 0, 1, 2],
        [3, 4, 5, 6, 7, 8],
        [9, 0, 1, 2, 3, 4],
    ]
    output_grid = [
        [6, 5, 4, 3, 2, 1],
        [2, 1, 0, 9, 8, 7],
        [8, 7, 6, 5, 4, 3],
        [4, 3, 2, 1, 0, 9],
    ]
    prompt_task = {
        "train": [
            {"input": input_grid, "output": output_grid},
            {"input": [[3, 3], [4, 4]], "output": [[5, 5], [6, 6]]},
        ],
        "test": [{"input": [[9]], "output": [[0]]}],
    }
    selector = {"task_key": "task_a", "augmentation_index": 11}

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="random_half",
        support_selector=selector,
    )
    reduced_again, _dropped_again, _info_again = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="support1_random_half",
        support_selector=selector,
    )

    possible = []
    for row_start in range(3):
        possible.append(
            (
                input_grid[row_start : row_start + 2],
                output_grid[row_start : row_start + 2],
            )
        )
    for col_start in range(4):
        possible.append(
            (
                [row[col_start : col_start + 3] for row in input_grid],
                [row[col_start : col_start + 3] for row in output_grid],
            )
        )

    assert dropped == 0
    assert info["mode"] == "support1_random_half"
    assert info["effective_mode"] == "support1_random_half"
    assert info["source_examples"] == 2
    assert info["final_examples"] == 1
    assert reduced["train"] == reduced_again["train"]
    assert len(reduced["train"]) == 1
    assert (reduced["train"][0]["input"], reduced["train"][0]["output"]) in possible
    assert all(example["output"] != [[0]] for example in reduced["train"])


def test_full1_colorrow_half5_keeps_full_support_last_and_preserves_it_when_limited():
    from src.modules import dataset_generator

    full_examples = [
        {"input": [[1, 2], [2, 3]], "output": [[4, 5], [5, 4]]},
        {"input": [[6, 6], [7, 8]], "output": [[8, 7], [6, 6]]},
        {"input": [[3, 4], [4, 0]], "output": [[9, 0], [0, 3]]},
    ]
    prompt_task = {
        "train": full_examples,
        "test": [{"input": [[9]], "output": [[0]]}],
    }

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=2,
        support_pair_mode="fit_full1_colorrow_half5",
        support_selector={"task_key": "task_a", "augmentation_index": 5, "loo_index": 1},
    )

    assert dropped == 1
    assert info["mode"] == "full1_color_row_random_half5"
    assert info["effective_mode"] == "full1_color_row_random_half5"
    assert info["final_examples"] == 2
    assert reduced["train"][-1] in full_examples
    assert reduced["train"][-1]["output"] != [[0]]
    assert reduced["train"][0] not in full_examples


def test_real1_color_row_keeps_one_real_support_then_summaries():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {"input": [[1, 1]], "output": [[2, 2]]},
            {"input": [[3, 4]], "output": [[5, 3]]},
        ],
        "test": [{"input": [[9]]}],
    }

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="real1_color_row",
    )

    assert dropped == 0
    assert info["final_examples"] == 2
    assert reduced["train"] == [
        {"input": [[1, 1]], "output": [[2, 2]]},
        {"input": [[3, 4]], "output": [[5, 3]]},
    ]


def test_real2_color_row_keeps_two_real_supports_then_summaries():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {"input": [[1, 1]], "output": [[2, 2]]},
            {"input": [[3, 3]], "output": [[4, 4]]},
            {"input": [[5, 6], [6, 8]], "output": [[7, 5], [8, 8]]},
        ],
        "test": [{"input": [[9]], "output": [[0]]}],
    }

    reduced, dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="real2_color_row",
    )

    assert dropped == 0
    assert info["mode"] == "real2_color_row"
    assert info["effective_mode"] == "real2_color_row"
    assert info["final_examples"] == 3
    assert reduced["train"] == [
        {"input": [[1, 1]], "output": [[2, 2]]},
        {"input": [[3, 3]], "output": [[4, 4]]},
        {"input": [[5, 6, 8]], "output": [[7, 5, 8]]},
    ]
    assert all(example["output"] != [[0]] for example in reduced["train"])


def test_mixed_color_row_selects_color_or_real1_by_selector_without_test_leakage():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {"input": [[1, 1]], "output": [[2, 2]]},
            {"input": [[3, 4]], "output": [[5, 3]]},
        ],
        "test": [{"input": [[9]], "output": [[0]]}],
    }

    seen: dict[str, list[dict]] = {}
    for idx in range(64):
        reduced, dropped, info = dataset_generator._apply_support_pair_policy(
            prompt_task,
            max_support_pairs=-1,
            support_pair_mode="mixed_color_row",
            support_selector={"task_key": "task_a", "augmentation_index": idx},
        )
        assert dropped == 0
        assert info["mode"] == "mixed_color_row"
        assert info["effective_mode"] in {"color_row", "real1_color_row"}
        assert reduced["test"] == prompt_task["test"]
        assert all(example["output"] != [[0]] for example in reduced["train"])
        seen.setdefault(info["effective_mode"], reduced["train"])

    assert set(seen) == {"color_row", "real1_color_row"}
    assert seen["color_row"] == [
        {"input": [[1]], "output": [[2]]},
        {"input": [[3, 4]], "output": [[5, 3]]},
    ]
    assert seen["real1_color_row"] == [
        {"input": [[1, 1]], "output": [[2, 2]]},
        {"input": [[3, 4]], "output": [[5, 3]]},
    ]


def test_smart_color_row_uses_color_summary_for_small_full_color_tasks():
    from src.modules import dataset_generator

    prompt_task = {
        "train": [
            {"input": [[0, 1, 2, 3, 4]], "output": [[5, 6, 7, 8, 9]]},
            {"input": [[9, 8, 7, 6, 5]], "output": [[4, 3, 2, 1, 0]]},
        ],
        "test": [{"input": [[0]]}],
    }

    reduced, _dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="smart_color_row",
    )

    assert info["mode"] == "smart_color_row"
    assert info["effective_mode"] == "color_row"
    assert reduced["train"] == [
        {"input": [[0, 1, 2, 3, 4]], "output": [[5, 6, 7, 8, 9]]},
        {"input": [[9, 8, 7, 6, 5]], "output": [[4, 3, 2, 1, 0]]},
    ]


def test_smart_color_row_keeps_real_support_for_large_tasks():
    from src.modules import dataset_generator

    large_grid = [[(r + c) % 10 for c in range(30)] for r in range(10)]
    prompt_task = {
        "train": [
            {"input": large_grid, "output": large_grid},
            {"input": large_grid, "output": large_grid},
        ],
        "test": [{"input": [[0]]}],
    }

    reduced, _dropped, info = dataset_generator._apply_support_pair_policy(
        prompt_task,
        max_support_pairs=-1,
        support_pair_mode="smart_color_row",
    )

    assert info["mode"] == "smart_color_row"
    assert info["effective_mode"] == "real1_color_row"
    assert reduced["train"][0] == {"input": large_grid, "output": large_grid}
    assert reduced["train"][1] == {
        "input": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
        "output": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
    }


def test_prep_ttt_dataset_preserves_group_key_for_paired_batches():
    from src.modules import dataset_generator

    train_ds, eval_ds = dataset_generator.prep_ttt_dataset(
        [
            {
                "prompt": "1=2;3=",
                "target": "4",
                "task_key": "task_a",
                "ttt_group_key": "task_a:aug0",
            }
        ],
        test_size=0.0,
    )

    assert len(train_ds) == 1
    assert len(eval_ds) == 0
    assert train_ds["ttt_group_key"] == ["task_a:aug0"]


def test_grouped_batch_sampler_keeps_augmentation_groups_together():
    from src.modules.training_worker import _GroupedBatchSampler

    group_keys = [
        "task_a:aug0",
        "task_a:aug0",
        "task_a:aug0",
        "task_a:aug0",
        "task_a:aug1",
        "task_a:aug1",
        "task_a:aug1",
        "task_a:aug1",
    ]
    sampler = _GroupedBatchSampler(group_keys, batch_size=4, seed=123)
    batches = list(sampler)

    assert len(batches) == 2
    assert sorted(len(batch) for batch in batches) == [4, 4]
    for batch in batches:
        assert len({group_keys[index] for index in batch}) == 1


def test_grouped_batch_sampler_can_keep_split_group_chunks_adjacent():
    from src.modules.training_worker import _GroupedBatchSampler

    group_keys = [
        "task_a:aug0",
        "task_a:aug0",
        "task_a:aug0",
        "task_a:aug0",
        "task_a:aug1",
        "task_a:aug1",
        "task_a:aug1",
        "task_a:aug1",
    ]
    sampler = _GroupedBatchSampler(
        group_keys,
        batch_size=2,
        seed=123,
        keep_group_chunks_adjacent=True,
    )
    batches = list(sampler)

    assert len(batches) == 4
    assert sorted(len(batch) for batch in batches) == [2, 2, 2, 2]
    batch_groups = [{group_keys[index] for index in batch} for batch in batches]
    assert all(len(groups) == 1 for groups in batch_groups)
    assert batch_groups[0] == batch_groups[1]
    assert batch_groups[2] == batch_groups[3]
    assert batch_groups[0] != batch_groups[2]
