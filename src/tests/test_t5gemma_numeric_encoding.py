from __future__ import annotations

from src.modules.t5gemma_numeric_encoding import (
    apply_digits_holdout_traversal_to_record,
    build_digits_holdout_prompt,
    build_digits_holdout_source,
    build_digits_holdout_target,
    grid_to_digits_string,
    messages_to_holdout_record,
    messages_to_holdout_records,
)


def test_build_digits_holdout_source_worked_example():
    demo_in = "00\n01"
    demo_out = "00\n11"
    test_in = "10\n01"
    source = build_digits_holdout_source([(demo_in, demo_out)], test_in)
    assert source == "00\n01=00\n11;10\n01="


def test_build_digits_holdout_prompt_from_task():
    task = {
        "train": [
            {"input": [[0, 0], [0, 1]], "output": [[0, 0], [1, 1]]},
        ],
        "test": [{"input": [[1, 0], [0, 1]]}],
    }
    prompt = build_digits_holdout_prompt(task)
    assert prompt == "00\n01=00\n11;10\n01="
    assert build_digits_holdout_target([[0, 1], [1, 1]]) == "01\n11"


def test_digits_holdout_snake_traversal_record():
    assert grid_to_digits_string([[1, 2], [3, 4], [5, 6]], traversal="snake") == "12\n43\n56"

    record = {
        "prompt": "12\n34=56\n78;90\n12=",
        "correct_answer": "01\n23",
        "metadata": {"source": "unit"},
    }
    transformed = apply_digits_holdout_traversal_to_record(record, traversal="snake")

    assert transformed is not None
    assert transformed["prompt"] == "12\n43=56\n87;90\n21="
    assert transformed["correct_answer"] == "01\n32"
    assert transformed["metadata"]["digits_traversal"] == "snake"
    assert transformed["metadata"]["snake_encoded"] is True


def test_digits_holdout_target_parses_without_dropping_rows():
    from src.modules.grid_utils import output_to_grid

    target = "880600\n880600\n000600\n666600\n000000"

    assert output_to_grid(target) == [
        [8, 8, 0, 6, 0, 0],
        [8, 8, 0, 6, 0, 0],
        [0, 0, 0, 6, 0, 0],
        [6, 6, 6, 6, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]


def test_messages_to_holdout_record():
    messages = [
        {"role": "user", "content": "00\n01"},
        {"role": "assistant", "content": "00\n11"},
        {"role": "user", "content": "10\n01"},
        {"role": "assistant", "content": "01\n11"},
    ]
    record = messages_to_holdout_record(messages)
    assert record is not None
    assert record["prompt"] == "00\n01=00\n11;10\n01="
    assert record["correct_answer"] == "01\n11"


def test_messages_to_holdout_record_color_row_support_mode():
    messages = [
        {"role": "user", "content": "12\n23"},
        {"role": "assistant", "content": "45\n54"},
        {"role": "user", "content": "66\n78"},
        {"role": "assistant", "content": "87\n66"},
        {"role": "user", "content": "99\n90"},
        {"role": "assistant", "content": "09\n99"},
    ]
    record = messages_to_holdout_record(messages, support_pair_mode="color_row")
    assert record is not None
    assert record["prompt"] == "123=45;678=876;99\n90="
    assert record["correct_answer"] == "09\n99"
    assert record["metadata"]["support_pair_mode"] == "color_row"
    assert record["metadata"]["support_pair_transformed"] is True
    assert record["metadata"]["source_support_pairs"] == 2
    assert record["metadata"]["final_support_pairs"] == 2


def test_messages_to_holdout_records_all_leave_one_out_grouped():
    messages = [
        {"role": "user", "content": "12\n23"},
        {"role": "assistant", "content": "45\n54"},
        {"role": "user", "content": "66\n78"},
        {"role": "assistant", "content": "87\n66"},
        {"role": "user", "content": "99\n90"},
        {"role": "assistant", "content": "09\n99"},
    ]
    records = messages_to_holdout_records(
        messages,
        support_pair_mode="color_row",
        holdouts_per_row=-1,
        holdout_strategy="all",
        group_key="row-7",
    )
    assert len(records) == 3
    assert [r["metadata"]["holdout_index"] for r in records] == [0, 1, 2]
    assert all(r["ttt_group_key"] == "row-7" for r in records)
    assert records[0]["prompt"] == "678=876;90=09;12\n23="
    assert records[0]["correct_answer"] == "45\n54"
    assert records[2]["prompt"] == "123=45;678=876;99\n90="
    assert records[2]["correct_answer"] == "09\n99"


def test_messages_to_holdout_records_full1_colorrow_half5_keeps_full_support_next_to_query():
    messages = [
        {"role": "user", "content": "12\n23"},
        {"role": "assistant", "content": "45\n54"},
        {"role": "user", "content": "66\n78"},
        {"role": "assistant", "content": "87\n66"},
        {"role": "user", "content": "34\n40"},
        {"role": "assistant", "content": "90\n03"},
        {"role": "user", "content": "99\n90"},
        {"role": "assistant", "content": "09\n99"},
    ]
    records = messages_to_holdout_records(
        messages,
        support_pair_mode="fit_full1_colorrow_half5",
        holdouts_per_row=1,
        holdout_strategy="last",
        support_reorders_per_holdout=3,
        group_key="row-7",
    )

    full_support_segments = {
        "12\n23=45\n54",
        "66\n78=87\n66",
        "34\n40=90\n03",
    }
    assert len(records) == 3
    for record in records:
        assert record["prompt"].endswith(";99\n90=")
        support_part = record["prompt"][: -len(";99\n90=")]
        assert support_part.rsplit(";", 1)[-1] in full_support_segments
        assert record["metadata"]["support_pair_mode"] == "full1_color_row_random_half5"
        assert record["metadata"]["sticky_full_support_right"] is True
        assert record["metadata"]["source_support_pairs"] == 3


def test_full1_colorrow_half5_reorders_do_not_change_full_support_choice():
    messages = [
        {"role": "user", "content": "12\n23"},
        {"role": "assistant", "content": "45\n54"},
        {"role": "user", "content": "66\n78"},
        {"role": "assistant", "content": "87\n66"},
        {"role": "user", "content": "34\n40"},
        {"role": "assistant", "content": "90\n03"},
        {"role": "user", "content": "55\n56"},
        {"role": "assistant", "content": "65\n55"},
        {"role": "user", "content": "99\n90"},
        {"role": "assistant", "content": "09\n99"},
    ]
    records = messages_to_holdout_records(
        messages,
        support_pair_mode="fit_full1_colorrow_half5",
        holdouts_per_row=1,
        holdout_strategy="last",
        support_reorders_per_holdout=6,
        group_key="row-7",
    )

    assert len(records) == 6
    full_indices = {record["metadata"]["sticky_full_support_index"] for record in records}
    last_supports = {
        record["prompt"][: -len(";99\n90=")].rsplit(";", 1)[-1]
        for record in records
    }
    assert len(full_indices) == 1
    assert len(last_supports) == 1
    assert {record["metadata"]["support_order_variant"] for record in records} == set(range(6))


def test_t5gemma2_1b_numericchars_config():
    import importlib

    module = importlib.import_module("src.modules.config.model_configs.t5gemma2_1b_numericchars_nvarc")
    general = module.MODEL_CONFIG["general"]
    training = module.MODEL_CONFIG["training"]
    inference = module.MODEL_CONFIG["inference"]

    assert general["prompt_format"] == "digits_holdout"
    assert training["loss_variant"] == "standard"
    assert training["label_smoothing"] == 0.0
    assert training["force_single_char_targets"] is True
    assert training["lora"]["dropout"] == 0.1
    assert training["lora"]["modules_to_save"] == ["embed_tokens", "lm_head"]
    assert training["hf_pretraining"]["arc_source"] == "nvarc_messages"
    assert training["hf_pretraining"]["support_pair_mode"] == "original"
    assert training["hf_pretraining"]["holdouts_per_row"] == 1
    assert training["hf_pretraining"]["holdout_strategy"] == "last"
    assert training["hf_pretraining"]["support_reorders_per_holdout"] == 1
    assert training["hf_pretraining"]["snake_fraction"] == 0.10
    assert inference["force_single_char_decoding"] is True


def test_t5gemma2_1b_numericchars_swp_env(monkeypatch):
    import importlib
    import sys

    module_name = "src.modules.config.model_configs.t5gemma2_1b_numericchars_nvarc"
    sys.modules.pop(module_name, None)
    monkeypatch.setenv("T5GEMMA2_1B_USE_SWP", "true")
    monkeypatch.setenv("T5GEMMA2_1B_SWP_SCALE", "0.25")
    monkeypatch.setenv("T5GEMMA2_1B_SWP_STEP_INTERVAL", "0")
    monkeypatch.setenv("T5GEMMA2_1B_SWP_APPLY_AT_START", "true")

    module = importlib.import_module(module_name)
    training = module.MODEL_CONFIG["training"]

    assert training["use_swp"] is True
    assert training["swp_scale"] == 0.25
    assert training["swp_step_interval"] == 0
    assert training["swp_apply_at_start"] is True

    sys.modules.pop(module_name, None)


def test_t5gemma_9b2b_ul2_it_numericchars_config(monkeypatch):
    import importlib
    import sys

    module_names = [
        "src.modules.config.model_configs.t5gemma_9b2b_ul2_it_numericchars_nvarc",
        "src.modules.config.model_configs.t5gemma2_1b_numericchars_nvarc",
    ]
    for module_name in module_names:
        sys.modules.pop(module_name, None)

    monkeypatch.setenv(
        "T5GEMMA_9B2B_NUMERICCHARS_MODEL_PATH",
        "/tmp/t5gemma-9b-2b-ul2-it-numericchars",
    )
    monkeypatch.setenv("T5GEMMA_9B2B_LOAD_IN_4BIT", "true")
    monkeypatch.setenv("T5GEMMA_9B2B_TRAIN_EMBEDDINGS_AND_LM_HEAD", "false")
    monkeypatch.setenv("T5GEMMA_9B2B_LORA_MODULES_TO_SAVE", "")
    monkeypatch.setenv("T5GEMMA_9B2B_LORA_TARGET_MODULES", "q_proj,v_proj")

    module = importlib.import_module(
        "src.modules.config.model_configs.t5gemma_9b2b_ul2_it_numericchars_nvarc"
    )
    general = module.MODEL_CONFIG["general"]
    training = module.MODEL_CONFIG["training"]

    assert module.MODEL_PATH == "/tmp/t5gemma-9b-2b-ul2-it-numericchars"
    assert general["model_variant"] == "t5gemma_9b2b_ul2_it_numericchars"
    assert general["prompt_format"] == "digits_holdout"
    assert general["bitsandbytes"]["load_in_4bit"] is True
    assert training["lora"]["target_modules"] == ["q_proj", "v_proj"]
    assert training["lora"]["modules_to_save"] == []


def test_retie_embeddings_preserves_t5gemma2_untied_checkpoint():
    import torch
    from transformers import AutoModelForSeq2SeqLM

    from src.modules.t5gemma_dropvision import apply_t5gemma2_dropvision_patch
    from src.modules.training_worker import _retie_embeddings

    model_name = "mindware/t5gemma2-1b-1b-custom-numericchars-dropvision"
    apply_t5gemma2_dropvision_patch(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="cpu",
        dtype=torch.bfloat16,
    )
    enc = model.model.encoder.text_model.embed_tokens.weight
    dec = model.model.decoder.embed_tokens.weight
    lm = model.lm_head.out_proj.weight
    assert enc.data_ptr() != dec.data_ptr()
    assert enc.data_ptr() != lm.data_ptr()

    assert _retie_embeddings(model) is False
    assert enc.data_ptr() != model.model.decoder.embed_tokens.weight.data_ptr()
    assert enc.data_ptr() != model.lm_head.out_proj.weight.data_ptr()


def test_t5gemma_config_requests_hf_pretraining():
    import importlib
    from src.modules.pipeline_orchestrator import _pretraining_requested

    module = importlib.import_module("src.modules.config.model_configs.t5gemma2_1b_numericchars_nvarc")
    training = module.MODEL_CONFIG["training"]
    assert _pretraining_requested(training) is True


def test_hf_pretraining_nvarc_messages_partition(monkeypatch):
    from src.modules.hf_pretraining import _sample_nvarc_messages_partition
    import random

    rows = [
        {
            "messages": [
                {"role": "user", "content": "00\n01"},
                {"role": "assistant", "content": "00\n11"},
                {"role": "user", "content": "10\n01"},
                {"role": "assistant", "content": "01\n11"},
            ]
        }
        for _ in range(3)
    ]

    class _Iter:
        def __iter__(self):
            return iter(rows)

    def _fake_build_dataset_iterator(*args, **kwargs):
        return _Iter()

    import src.modules.hf_pretraining as hf_pretraining

    monkeypatch.setattr(hf_pretraining, "_build_dataset_iterator", _fake_build_dataset_iterator)
    records = _sample_nvarc_messages_partition(
        {"dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced"},
        2,
        random.Random(0),
        True,
        16,
        0,
        verbose=False,
    )
    assert len(records) == 2
    assert records[0]["prompt"] == "00\n01=00\n11;10\n01="
    assert records[0]["correct_answer"] == "01\n11"


def test_hf_pretraining_nvarc_messages_color_row_partition(monkeypatch):
    from src.modules.hf_pretraining import _sample_nvarc_messages_partition
    import random

    rows = [
        {
            "messages": [
                {"role": "user", "content": "12\n23"},
                {"role": "assistant", "content": "45\n54"},
                {"role": "user", "content": "99\n90"},
                {"role": "assistant", "content": "09\n99"},
            ]
        }
        for _ in range(2)
    ]

    class _Iter:
        def __iter__(self):
            return iter(rows)

    def _fake_build_dataset_iterator(*args, **kwargs):
        return _Iter()

    import src.modules.hf_pretraining as hf_pretraining

    monkeypatch.setattr(hf_pretraining, "_build_dataset_iterator", _fake_build_dataset_iterator)
    records = _sample_nvarc_messages_partition(
        {
            "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
            "support_pair_mode": "color_row",
        },
        2,
        random.Random(0),
        True,
        16,
        0,
        verbose=False,
    )
    assert len(records) == 2
    assert records[0]["prompt"] == "123=45;99\n90="
    assert records[0]["correct_answer"] == "09\n99"
    assert records[0]["metadata"]["support_pair_mode"] == "color_row"


def test_hf_pretraining_nvarc_messages_multi_holdout_partition(monkeypatch):
    from src.modules.hf_pretraining import _sample_nvarc_messages_partition
    import random

    rows = [
        {
            "messages": [
                {"role": "user", "content": "12\n23"},
                {"role": "assistant", "content": "45\n54"},
                {"role": "user", "content": "66\n78"},
                {"role": "assistant", "content": "87\n66"},
                {"role": "user", "content": "99\n90"},
                {"role": "assistant", "content": "09\n99"},
            ]
        }
    ]

    class _Iter:
        def __iter__(self):
            return iter(rows)

    def _fake_build_dataset_iterator(*args, **kwargs):
        return _Iter()

    import src.modules.hf_pretraining as hf_pretraining

    monkeypatch.setattr(hf_pretraining, "_build_dataset_iterator", _fake_build_dataset_iterator)
    records = _sample_nvarc_messages_partition(
        {
            "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
            "support_pair_mode": "color_row",
            "holdouts_per_row": -1,
            "holdout_strategy": "all",
            "preserve_record_order": True,
        },
        3,
        random.Random(0),
        True,
        16,
        0,
        verbose=False,
    )
    assert len(records) == 3
    assert [r["metadata"]["holdout_index"] for r in records] == [0, 1, 2]
    assert len({r["ttt_group_key"] for r in records}) == 1


def test_hf_pretraining_nvarc_messages_support_reorders(monkeypatch):
    from src.modules.hf_pretraining import _sample_nvarc_messages_partition
    import random

    rows = [
        {
            "messages": [
                {"role": "user", "content": "12\n23"},
                {"role": "assistant", "content": "45\n54"},
                {"role": "user", "content": "66\n78"},
                {"role": "assistant", "content": "87\n66"},
                {"role": "user", "content": "99\n90"},
                {"role": "assistant", "content": "09\n99"},
            ]
        }
    ]

    class _Iter:
        def __iter__(self):
            return iter(rows)

    def _fake_build_dataset_iterator(*args, **kwargs):
        return _Iter()

    import src.modules.hf_pretraining as hf_pretraining

    monkeypatch.setattr(hf_pretraining, "_build_dataset_iterator", _fake_build_dataset_iterator)
    records = _sample_nvarc_messages_partition(
        {
            "dataset_name": "mindware/nvarc-augmented-rebuilt-v2-balanced",
            "support_pair_mode": "color_row",
            "holdouts_per_row": 1,
            "holdout_strategy": "last",
            "support_reorders_per_holdout": 2,
            "preserve_record_order": True,
        },
        2,
        random.Random(0),
        True,
        16,
        0,
        verbose=False,
    )
    assert len(records) == 2
    assert [r["metadata"]["support_order_variant"] for r in records] == [0, 1]
    assert records[0]["prompt"] == "123=45;678=876;99\n90="
    assert records[1]["prompt"] == "678=876;123=45;99\n90="
