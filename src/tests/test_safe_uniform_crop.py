from __future__ import annotations

from src.modules import giotto as giotto_mod
from src.modules.giotto import GiottoSettings, build_giotto_inference_payload, build_giotto_ttt_items, invert_view_on_output
from src.modules.safe_uniform_crop import (
    SAFE_UNIFORM_CROP_DECODER_KEY,
    attach_safe_uniform_crop_to_decoder,
    crop_task_with_safe_uniform_crop,
    derive_safe_uniform_crop_spec,
    restore_grid_with_spec,
)
from src.modules.transformations import apply_decoder_description


def _crop_task() -> dict:
    return {
        "train": [
            {
                "input": [
                    [7, 7, 7, 7, 7],
                    [1, 2, 3, 4, 7],
                    [5, 6, 1, 2, 7],
                    [3, 4, 5, 6, 7],
                ],
                "output": [
                    [7, 7, 7, 7, 7],
                    [2, 3, 4, 5, 7],
                    [6, 1, 2, 3, 7],
                    [4, 5, 6, 1, 7],
                ],
            },
            {
                "input": [
                    [7, 7, 7, 7, 7],
                    [2, 1, 4, 3, 7],
                    [6, 5, 2, 1, 7],
                    [4, 3, 6, 5, 7],
                ],
                "output": [
                    [7, 7, 7, 7, 7],
                    [3, 2, 5, 4, 7],
                    [1, 6, 3, 2, 7],
                    [5, 4, 1, 6, 7],
                ],
            },
        ],
        "test": [
            {
                "input": [
                    [7, 7, 7, 7, 7],
                    [1, 3, 5, 2, 7],
                    [4, 6, 2, 5, 7],
                    [6, 4, 1, 3, 7],
                ]
            }
        ],
    }


def test_safe_uniform_crop_derives_crops_and_restores_decoder():
    task = _crop_task()
    cropped, spec = crop_task_with_safe_uniform_crop(task)

    assert spec is not None
    assert spec["rows"] == [{"index": 0, "color": 7}]
    assert spec["cols"] == [{"index": 4, "color": 7}]
    assert cropped["train"][0]["input"] == [
        [1, 2, 3, 4],
        [5, 6, 1, 2],
        [3, 4, 5, 6],
    ]

    cropped_prediction = [
        [2, 3, 4, 5],
        [6, 1, 2, 3],
        [4, 5, 6, 1],
    ]
    expected = task["train"][0]["output"]
    assert restore_grid_with_spec(cropped_prediction, spec) == expected

    decoder = attach_safe_uniform_crop_to_decoder({"geom_name": "identity", "colmap_inv": {}}, spec)
    assert apply_decoder_description(cropped_prediction, decoder) == expected


def test_safe_uniform_crop_rejects_non_matching_test_input():
    task = _crop_task()
    task["test"][0]["input"][0][0] = 1

    assert derive_safe_uniform_crop_spec(task) is None


def test_safe_uniform_crop_rejects_non_common_support_lines():
    task = _crop_task()
    task["train"][1]["output"][0][0] = 1

    assert derive_safe_uniform_crop_spec(task) is None


def test_giotto_payload_crops_prompts_and_restores_view_output():
    task = _crop_task()
    cropped, spec = crop_task_with_safe_uniform_crop(task)
    assert spec is not None
    settings = GiottoSettings(
        enabled=True,
        generation_num_views=8,
        serialization_format="digits_holdout",
        safe_uniform_crop_enabled=True,
    )

    payload = build_giotto_inference_payload(task, settings, seed=123)

    assert payload["scoring_task"]["test"][0]["input"] == task["test"][0]["input"]
    assert payload["original_task"]["test"][0]["input"] == cropped["test"][0]["input"]
    assert all(SAFE_UNIFORM_CROP_DECODER_KEY in view for view in payload["views"])
    assert all(
        sum(len(row) for row in view_task["test"][0]["input"]) == 12
        for view_task in payload["tasks"]
    )

    view = payload["views"][0]
    color_map = {src: dst for dst, src in view["color_inverse"].items()}
    view_grid = giotto_mod._apply_transform(cropped["train"][0]["output"], view["transform_name"])
    view_grid = giotto_mod._apply_color_map_to_grid(view_grid, color_map)

    assert invert_view_on_output(view_grid, view) == task["train"][0]["output"]


def test_giotto_ttt_items_use_cropped_prompt_and_target(monkeypatch):
    task = _crop_task()
    monkeypatch.setattr(giotto_mod, "_make_color_map", lambda _rng: {idx: idx for idx in range(10)})
    settings = GiottoSettings(
        enabled=True,
        serialization_format="digits_holdout",
        ttt_use_all_d4=False,
        ttt_color_permutations=1,
        ttt_demo_reorders=1,
        safe_uniform_crop_enabled=True,
    )

    items = build_giotto_ttt_items(task, settings, task_key="safe_crop", seed=7)

    assert items
    assert all("77777" not in item["prompt"] for item in items)
    assert all("77777" not in item["target"] for item in items)
