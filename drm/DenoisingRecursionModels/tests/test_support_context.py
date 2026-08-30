from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from dataset.common import PuzzleDatasetMetadata
from drm_optimizers import make_dense_optimizer
from models.codet5_support import (
    CodeT5SupportEncoder,
    build_codet5_legacy_support_prompt,
    build_original_encoder_support_prompt,
    drm_arc_sequence_to_grid,
    tokenize_codet5_support_prompts,
)
from models.recursive_reasoning.rm import SupportSetEncoder
import numpy as np
from puzzle_dataset import (
    PuzzleDataset,
    PuzzleDatasetConfig,
    _CyclingGroupSampler,
    allocate_weighted_batch_sizes,
)
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


def _arc_sequence(grid: list[list[int]], *, row: int = 0, column: int = 0):
    canvas = np.zeros((30, 30), dtype=np.uint8)
    values = np.asarray(grid, dtype=np.uint8) + 2
    height, width = values.shape
    canvas[row : row + height, column : column + width] = values
    if row + height < 30:
        canvas[row + height, column : column + width] = 1
    if column + width < 30:
        canvas[row : row + height, column + width] = 1
    return canvas.reshape(-1)


class _FakeCodeT5Encoder(torch.nn.Module):
    def __init__(self, width: int = 8):
        super().__init__()
        self.config = SimpleNamespace(d_model=width)
        self.embedding = torch.nn.Embedding(64, width)

    def forward(self, *, input_ids, attention_mask, return_dict):
        assert return_dict is True
        assert input_ids.shape == attention_mask.shape
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class _FakeCausalEncoder(torch.nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width, model_type="qwen3")
        self.anchor = torch.nn.Parameter(torch.ones(()))

    def forward(
        self, *, input_ids, attention_mask, return_dict, use_cache
    ):
        assert return_dict is True
        assert use_cache is False
        positions = torch.arange(
            input_ids.shape[1], device=input_ids.device, dtype=torch.float32
        )
        states = positions.view(1, -1, 1).expand(
            input_ids.shape[0], -1, self.config.hidden_size
        )
        return SimpleNamespace(last_hidden_state=states * self.anchor)


def test_codet5_legacy_prompt_contains_support_outputs_but_no_query_output() -> None:
    support_inputs = np.stack(
        (_arc_sequence([[0, 1], [2, 3]]), _arc_sequence([[8]]))
    )
    support_labels = np.stack(
        (_arc_sequence([[3, 2], [1, 0]]), _arc_sequence([[9]]))
    )
    prompt = build_codet5_legacy_support_prompt(
        support_inputs,
        support_labels,
        np.asarray([True, False]),
        _arc_sequence([[4, 5, 6]], row=4, column=7),
    )

    assert prompt == (
        "solve: train input1 01 23 output1 5 2 2 3210 32 10. "
        "test tinput1 456 toutput1 "
    )
    assert "output2" not in prompt
    assert prompt.endswith("toutput1 ")
    assert drm_arc_sequence_to_grid(_arc_sequence([[4, 5, 6]], row=4, column=7)) == [
        [4, 5, 6]
    ]


def test_original_encoder_prompt_formats_match_each_pretrained_family() -> None:
    support_inputs = np.stack((_arc_sequence([[0, 1], [2, 3]]),))
    support_labels = np.stack((_arc_sequence([[3, 2], [1, 0]]),))
    mask = np.asarray([True])
    query = _arc_sequence([[4, 5, 6]])

    digits = build_original_encoder_support_prompt(
        support_inputs,
        support_labels,
        mask,
        query,
        prompt_format="digits_holdout",
    )
    assert digits == "01\n23=32\n10;456="

    giotto = build_original_encoder_support_prompt(
        support_inputs,
        support_labels,
        mask,
        query,
        prompt_format="giotto_tokens",
    )
    assert giotto.startswith("<|row_by_row|><|start_example|><|start_input|>")
    assert "<|color_0|><|color_1|>" in giotto
    assert "<|start_output|>" in giotto
    assert giotto.endswith("<|end_input|>")

    nvarc = build_original_encoder_support_prompt(
        support_inputs,
        support_labels,
        mask,
        query,
        prompt_format="nvarc_chat",
    )
    assert nvarc == (
        "<|im_start|>user\n01\n23<|im_end|><|im_start|>assistant\n"
        "32\n10<|im_end|><|im_start|>user\n456<|im_end|>"
        "<|im_start|>assistant\n"
    )


def test_giotto_prompt_uses_original_pair_tokenizer_call() -> None:
    class RecordingTokenizer:
        pad_token_id = 0

        def __init__(self):
            self.payload = None

        def __call__(self, payload, **_kwargs):
            self.payload = payload
            return {
                "input_ids": np.asarray([[1, 2], [3, 0]], dtype=np.int64),
                "attention_mask": np.asarray([[1, 1], [1, 0]], dtype=np.int64),
            }

    tokenizer = RecordingTokenizer()
    input_ids, attention_mask, pad_id = tokenize_codet5_support_prompts(
        ["prompt-a", "prompt-b"],
        model_path="unused",
        max_length=16,
        prompt_format="giotto_tokens",
        tokenizer=tokenizer,
    )
    assert tokenizer.payload == [("prompt-a", ""), ("prompt-b", "")]
    assert input_ids.shape == attention_mask.shape == (2, 2)
    assert pad_id == 0


def test_support_tokenizer_can_preserve_query_suffix_on_truncation() -> None:
    class RecordingTokenizer:
        pad_token_id = 0
        truncation_side = "right"

        def __init__(self):
            self.side_during_call = None

        def __call__(self, _payload, **_kwargs):
            self.side_during_call = self.truncation_side
            return {
                "input_ids": np.asarray([[1, 2]], dtype=np.int64),
                "attention_mask": np.asarray([[1, 1]], dtype=np.int64),
            }

    tokenizer = RecordingTokenizer()
    tokenize_codet5_support_prompts(
        ["support then query suffix"],
        model_path="unused",
        max_length=16,
        truncation_side="left",
        tokenizer=tokenizer,
    )
    assert tokenizer.side_during_call == "left"
    assert tokenizer.truncation_side == "right"


def test_frozen_codet5_encoder_trains_adapter_not_encoder() -> None:
    torch.manual_seed(0)
    frozen = _FakeCodeT5Encoder(width=8)
    encoder = CodeT5SupportEncoder(
        model_path="/kaggle/input/codet5_small",
        hidden_size=16,
        freeze=True,
        encoder=frozen,
    )
    input_ids = torch.randint(0, 64, (3, 12))
    attention_mask = torch.tensor(
        [[1] * 12, [1] * 8 + [0] * 4, [1] * 4 + [0] * 8]
    )
    encoded = encoder(
        input_ids,
        attention_mask,
        torch.tensor([True, True, False]),
    )

    assert encoded.shape == (3, 16)
    torch.testing.assert_close(encoded[2], encoder.no_support)
    encoded.sum().backward()
    assert encoder.project[-1].weight.grad is not None
    assert all(parameter.grad is None for parameter in frozen.parameters())
    assert all(not parameter.requires_grad for parameter in frozen.parameters())


def test_longt5_runtime_uses_inherited_shared_embedding_not_separate_alias() -> None:
    class FakeStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 8)

    class FakeLongT5(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(d_model=8, model_type="longt5")
            self.shared = torch.nn.Embedding(32, 8)
            self.encoder = FakeStack()
            with torch.no_grad():
                self.shared.weight.fill_(0.25)
                self.encoder.embed_tokens.weight.fill_(-0.75)

    inherited = FakeLongT5()
    encoder = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=inherited,
    )

    assert inherited.encoder.embed_tokens is inherited.shared
    assert inherited.encoder.embed_tokens.weight.data_ptr() == inherited.shared.weight.data_ptr()
    torch.testing.assert_close(
        inherited.encoder.embed_tokens.weight,
        torch.full_like(inherited.encoder.embed_tokens.weight, 0.25),
    )
    assert all(not parameter.requires_grad for parameter in encoder.encoder.parameters())


def test_t5_support_encoder_selects_explicit_depth_ordered_layers() -> None:
    class FakeStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 8)
            self.block = torch.nn.ModuleList(
                [torch.nn.Linear(8, 8, bias=False) for _ in range(8)]
            )

    class FakeT5(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(d_model=8, model_type="t5")
            self.shared = torch.nn.Embedding(32, 8)
            self.encoder = FakeStack()

        def get_input_embeddings(self):
            return self.shared

    inherited = FakeT5()
    original_blocks = list(inherited.encoder.block)
    encoder = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=inherited,
        encoder_layer_indices=(0, 3, -2, -1),
    )

    assert encoder.encoder_layer_limit == 0
    assert encoder.encoder_layer_indices == (0, 3, 6, 7)
    assert list(inherited.encoder.block) == [
        original_blocks[index] for index in (0, 3, 6, 7)
    ]


@pytest.mark.parametrize(
    ("layer_limit", "indices", "message"),
    [
        (2, (0, 3), "mutually exclusive"),
        (0, (0, 3, 3), "unique and depth-ordered"),
        (0, (3, 1), "unique and depth-ordered"),
        (0, (0, 8), "outside the checkpoint depth"),
    ],
)
def test_t5_support_encoder_rejects_invalid_explicit_layer_selection(
    layer_limit: int, indices: tuple[int, ...], message: str
) -> None:
    class FakeStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.ModuleList(
                [torch.nn.Linear(8, 8, bias=False) for _ in range(8)]
            )

    class FakeT5(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(d_model=8, model_type="t5")
            self.encoder = FakeStack()

    with pytest.raises(ValueError, match=message):
        CodeT5SupportEncoder(
            model_path="unused",
            hidden_size=16,
            freeze=True,
            encoder=FakeT5(),
            encoder_layer_limit=layer_limit,
            encoder_layer_indices=indices,
        )


def test_frozen_support_encoder_microbatch_matches_full_batch() -> None:
    torch.manual_seed(3)
    full = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=_FakeCodeT5Encoder(width=8),
        encoder_microbatch_size=0,
    )
    chunked = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=_FakeCodeT5Encoder(width=8),
        encoder_microbatch_size=2,
    )
    chunked.load_state_dict(full.state_dict())
    input_ids = torch.randint(0, 64, (5, 12))
    attention_mask = torch.tensor(
        [
            [1] * 12,
            [1] * 9 + [0] * 3,
            [1] * 7 + [0] * 5,
            [1] * 5 + [0] * 7,
            [1] * 3 + [0] * 9,
        ]
    )
    has_support = torch.tensor([True, True, True, True, False])
    with torch.inference_mode():
        expected = full(input_ids, attention_mask, has_support)
        actual = chunked(input_ids, attention_mask, has_support)
    assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-7)


def test_frozen_support_encoder_length_sort_restores_original_row_order() -> None:
    torch.manual_seed(4)
    unsorted = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=_FakeCodeT5Encoder(width=8),
        encoder_microbatch_size=2,
    )
    sorted_encoder = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=_FakeCodeT5Encoder(width=8),
        encoder_microbatch_size=2,
        sort_by_length=True,
    )
    sorted_encoder.load_state_dict(unsorted.state_dict())
    input_ids = torch.randint(0, 64, (6, 13))
    attention_mask = torch.tensor(
        [
            [1] * 4 + [0] * 9,
            [1] * 13,
            [1] * 6 + [0] * 7,
            [1] * 11 + [0] * 2,
            [1] * 2 + [0] * 11,
            [0] * 13,
        ]
    )
    has_support = torch.tensor([True, True, True, True, True, False])
    with torch.inference_mode():
        expected = unsorted(input_ids, attention_mask, has_support)
        actual = sorted_encoder(input_ids, attention_mask, has_support)
    assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-7)


def test_codet5_encoder_accepts_empty_padding_rows_without_encoding_them() -> None:
    encoder = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=_FakeCodeT5Encoder(width=8),
    )
    output = encoder(
        torch.tensor([[1, 2, 3, 0], [0, 0, 0, 0]]),
        torch.tensor([[1, 1, 1, 0], [0, 0, 0, 0]]),
        torch.tensor([True, False]),
    )

    assert output.shape == (2, 16)
    torch.testing.assert_close(output[1], encoder.no_support)
    output.sum().backward()
    assert encoder.project[-1].weight.grad is not None
    assert encoder.no_support.grad is not None


def test_codet5_encoder_rejects_empty_rows_marked_as_supported() -> None:
    encoder = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=16,
        freeze=True,
        encoder=_FakeCodeT5Encoder(width=8),
    )

    with pytest.raises(ValueError, match="marked present"):
        encoder(
            torch.zeros((1, 4), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.long),
            torch.ones(1, dtype=torch.bool),
        )


def test_causal_support_encoder_uses_last_non_padding_state() -> None:
    class ParameterizedIdentity(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))

        def forward(self, value):
            return value * self.scale

    encoder = CodeT5SupportEncoder(
        model_path="unused",
        hidden_size=4,
        freeze=True,
        pooling="auto",
        encoder=_FakeCausalEncoder(width=4),
    )
    encoder.project = ParameterizedIdentity()
    encoder.output_scale = 1.0
    output = encoder(
        torch.ones((2, 5), dtype=torch.long),
        torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 0]]),
        torch.ones(2, dtype=torch.bool),
    )

    assert encoder.pooling == "last"
    torch.testing.assert_close(output[0], torch.full((4,), 2.0))
    torch.testing.assert_close(output[1], torch.full((4,), 3.0))


def test_codet5_zero_output_adapter_is_function_preserving_and_trainable() -> None:
    torch.manual_seed(0)
    encoder = CodeT5SupportEncoder(
        model_path="/kaggle/input/codet5_small",
        hidden_size=16,
        freeze=True,
        zero_init_output=True,
        encoder=_FakeCodeT5Encoder(width=8),
    )
    output = encoder(
        torch.randint(0, 64, (2, 7)),
        torch.ones((2, 7), dtype=torch.int64),
        torch.ones(2, dtype=torch.bool),
    )

    assert torch.count_nonzero(output) == 0
    output.sum().backward()
    assert encoder.project[-1].weight.grad is not None
    assert torch.count_nonzero(encoder.project[-1].weight.grad) > 0
    assert all(parameter.grad is None for parameter in encoder.encoder.parameters())


def test_dense_optimizer_excludes_frozen_encoder_parameters() -> None:
    module = torch.nn.Module()
    module.encoder = torch.nn.Linear(4, 4)
    module.adapter = torch.nn.Linear(4, 4)
    module.encoder.requires_grad_(False)
    optimizer = make_dense_optimizer(
        module,
        optimizer_name="adamw",
        lr=1e-4,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        muon_lr=0.02,
        muon_momentum=0.95,
    )
    optimized = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimized == {id(parameter) for parameter in module.adapter.parameters()}
    assert not optimized.intersection(
        id(parameter) for parameter in module.encoder.parameters()
    )


def test_codet5_support_architecture_keeps_kaggle_model_contract() -> None:
    text = (
        ROOT / "configs" / "arch" / "drm_support_w512_c4_codet5.yaml"
    ).read_text(encoding="utf-8")
    assert "support_encoder_type: codet5" in text
    assert "support_codet5_model_path:" in text
    assert "/kaggle/input/codet5_small" in text
    assert "support_codet5_freeze: true" in text

    runner = (
        ROOT / "scripts" / "run_local_arc1_codet5_support.sh"
    ).read_text(encoding="utf-8")
    assert "DRM_CODET5_MODEL_PATH:-/kaggle/input/codet5_small" in runner
    assert "DRM_TTT_BATCH_SIZE:-4" in runner
    assert "DRM_GRADIENT_ACCUMULATION_STEPS:-16" in runner
    assert "DRM_ALLOW_BUSY_GPU:-0" in runner


def test_large_support_queue_pins_each_staged_model_path() -> None:
    runner = (
        ROOT
        / "scripts"
        / "queue_gh200_w1280_large_support_encoders_arc1.sh"
    ).read_text(encoding="utf-8")

    # Fine-tuning and evaluation each compose the named Hydra config again.
    # Pin the staged path in both calls instead of resolving the Kaggle default.
    override = '"arch.support_codet5_model_path=${MODEL[$arm]}"'
    assert runner.count(override) == 2
    assert "t5gemma2_1b_longmix_chunk129_merged_20260815" in runner
    assert "T5GEMMA_MERGE_MANIFEST_SHA256" in runner
    assert "merge_manifest_sha256" in runner


def _dataset_shell(max_examples: int = 3) -> PuzzleDataset:
    dataset = object.__new__(PuzzleDataset)
    dataset.config = PuzzleDatasetConfig(
        seed=0,
        dataset_paths=["unused"],
        global_batch_size=4,
        test_set_mode=False,
        epochs_per_iter=1,
        rank=0,
        num_replicas=1,
        support_context=True,
        support_max_examples=max_examples,
    )
    return dataset


def test_weighted_batch_allocation_preserves_family_mixture_in_expectation() -> None:
    counts = allocate_weighted_batch_sizes(
        128,
        [0.80, 0.15, 0.05],
        [5.532, 4.846, 4.235],
    )
    assert counts == [106, 17, 5]
    assert sum(counts) == 128


def test_weighted_batch_allocation_can_target_example_mixture_directly() -> None:
    counts = allocate_weighted_batch_sizes(
        64,
        [0.80, 0.15, 0.05],
        [1.0, 1.0, 1.0],
    )
    assert counts == [51, 10, 3]
    assert sum(counts) == 64


def test_w1280_long_pretraining_requests_example_weight_semantics() -> None:
    text = (
        ROOT / "configs" / "cfg_pretrain_support_idfree_w1280_c4_long.yaml"
    ).read_text(encoding="utf-8")
    assert "data_sampling_weights: [0.80, 0.15, 0.05]" in text
    assert "data_sampling_weight_unit: example" in text


def test_cycling_group_sampler_covers_pool_before_repeating() -> None:
    rng = np.random.Generator(np.random.Philox(seed=7))
    sampler = _CyclingGroupSampler(rng, group_count=4)
    puzzle_indices = np.arange(5, dtype=np.int32)
    group_indices = np.arange(5, dtype=np.int32)

    _examples, puzzles = sampler.sample_examples(
        puzzle_indices, group_indices, count=8
    )

    assert set(puzzles[:4].tolist()) == {0, 1, 2, 3}
    assert set(puzzles[4:].tolist()) == {0, 1, 2, 3}


def _write_weighted_pool(
    path: Path, value: int, *, examples_per_puzzle: int = 2
) -> None:
    train = path / "train"
    train.mkdir(parents=True)
    total_examples = 2 * examples_per_puzzle
    inputs = np.full((total_examples, 900), value, dtype=np.uint8)
    labels = np.full((total_examples, 900), value + 1, dtype=np.uint8)
    np.save(train / "all__inputs.npy", inputs)
    np.save(train / "all__labels.npy", labels)
    np.save(train / "all__puzzle_identifiers.npy", np.array([1, 2], np.int32))
    np.save(
        train / "all__puzzle_indices.npy",
        np.array([0, examples_per_puzzle, total_examples], np.int32),
    )
    np.save(train / "all__group_indices.npy", np.array([0, 1, 2], np.int32))
    metadata = PuzzleDatasetMetadata(
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        vocab_size=13,
        seq_len=900,
        mask_token_id=12,
        num_puzzle_identifiers=3,
        total_groups=2,
        mean_puzzle_examples=float(examples_per_puzzle),
        total_puzzles=2,
        sets=["all"],
    )
    (train / "dataset.json").write_text(
        json.dumps(metadata.model_dump()), encoding="utf-8"
    )


def test_weighted_multi_pool_batch_mixes_sources_and_offsets_identifiers(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_weighted_pool(first, 2)
    _write_weighted_pool(second, 4)
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=11,
            dataset_paths=[str(first), str(second)],
            data_sampling_weights=[0.5, 0.5],
            global_batch_size=6,
            test_set_mode=False,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
        )
    )

    _set_name, batch, effective_batch = next(iter(dataset))

    assert effective_batch == 6
    assert dataset.metadata.num_puzzle_identifiers == 5
    identifiers = batch["puzzle_identifiers"].numpy()
    assert np.count_nonzero(identifiers <= 2) == 3
    assert np.count_nonzero(identifiers >= 3) == 3
    assert set(batch["inputs"][:, 0].tolist()) == {2, 4}


def test_weighted_multi_pool_example_mode_ignores_unequal_puzzle_sizes(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_weighted_pool(first, 2, examples_per_puzzle=1)
    _write_weighted_pool(second, 4, examples_per_puzzle=4)
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=11,
            dataset_paths=[str(first), str(second)],
            data_sampling_weights=[0.75, 0.25],
            data_sampling_weight_unit="example",
            global_batch_size=8,
            test_set_mode=False,
            epochs_per_iter=1,
            rank=0,
            num_replicas=1,
        )
    )

    _set_name, batch, effective_batch = next(iter(dataset))

    assert effective_batch == 8
    assert np.count_nonzero(batch["inputs"][:, 0].numpy() == 2) == 6
    assert np.count_nonzero(batch["inputs"][:, 0].numpy() == 4) == 2


def test_train_support_context_is_leave_one_out_and_task_local() -> None:
    dataset = _dataset_shell()
    inputs = np.repeat(np.arange(4, dtype=np.uint8)[:, None], 9, axis=1)
    labels = inputs + 4
    context = dataset._support_context_from_batch(
        inputs,
        labels,
        np.asarray([7, 7, 7, 8], dtype=np.int32),
    )

    assert context["support_mask"].sum(axis=1).tolist() == [2, 2, 2, 0]
    for row in range(3):
        seen = context["support_inputs"][row, context["support_mask"][row], 0]
        assert row not in seen.tolist()
        assert set(seen.tolist()) == ({0, 1, 2} - {row})


def test_train_eval_support_uses_full_pool_and_excludes_current_row() -> None:
    dataset = _dataset_shell(max_examples=3)
    pool = {
        "inputs": np.repeat(np.arange(5, dtype=np.uint8)[:, None], 9, axis=1),
        "labels": np.repeat(np.arange(5, dtype=np.uint8)[:, None], 9, axis=1) + 5,
        "puzzle_indices": np.asarray([0, 3, 5], dtype=np.int32),
    }

    context = dataset._support_context_for_training_rows(
        pool,
        np.asarray([1, 3], dtype=np.int64),
        np.asarray([0, 1], dtype=np.int32),
    )

    assert context["support_mask"].sum(axis=1).tolist() == [2, 1]
    assert context["support_inputs"][0, :2, 0].tolist() == [0, 2]
    assert context["support_inputs"][1, :1, 0].tolist() == [4]


def test_support_encoder_uses_demonstration_outputs_and_backpropagates() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(vocab_size=13, hidden_size=32, channels=16)
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[True, True, False], [True, False, False]])

    first = encoder(support_inputs, support_labels, support_mask)
    changed_labels = support_labels.clone()
    changed_labels[0, 0] = (changed_labels[0, 0] + 1) % 12
    second = encoder(support_inputs, changed_labels, support_mask)
    assert not torch.allclose(first[0], second[0])

    first.sum().backward()
    assert encoder.project[-1].weight.grad is not None


def test_support_diffmap_changes_when_transition_changes() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        diffmap=True,
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = support_inputs.clone()
    support_mask = torch.tensor([[True, True, False], [True, False, False]])
    unchanged = encoder(support_inputs, support_labels, support_mask)
    changed_labels = support_labels.clone()
    changed_labels[0, 0, 0] = (changed_labels[0, 0, 0] + 1) % 12
    changed = encoder(support_inputs, changed_labels, support_mask)
    assert not torch.allclose(unchanged[0], changed[0])
    assert encoder.transition_embedding is not None


def test_mean_max_support_pooling_is_permutation_invariant() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        pooling="mean_max",
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[True, True, False], [True, True, True]])
    original = encoder(support_inputs, support_labels, support_mask)
    permutation = torch.tensor([1, 0, 2])
    permuted = encoder(
        support_inputs[:, permutation],
        support_labels[:, permutation],
        support_mask[:, permutation],
    )
    torch.testing.assert_close(original, permuted)


def test_query_attention_depends_on_query_but_not_query_labels() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        pooling="query_attention",
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[True, True, False], [True, True, True]])
    query_inputs = torch.randint(0, 12, (2, 16))
    first = encoder(
        support_inputs,
        support_labels,
        support_mask,
        query_inputs=query_inputs,
    )
    changed_query = query_inputs.clone()
    changed_query[0] = (changed_query[0] + 1) % 12
    second = encoder(
        support_inputs,
        support_labels,
        support_mask,
        query_inputs=changed_query,
    )
    assert not torch.allclose(first[0], second[0])


def test_query_attention_accepts_dataset_integer_support_mask() -> None:
    torch.manual_seed(0)
    encoder = SupportSetEncoder(
        vocab_size=13,
        hidden_size=32,
        channels=16,
        pooling="query_attention",
    )
    support_inputs = torch.randint(0, 12, (2, 3, 16))
    support_labels = torch.randint(0, 12, (2, 3, 16))
    support_mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.int32)
    query_inputs = torch.randint(0, 12, (2, 16))

    encoded = encoder(
        support_inputs,
        support_labels,
        support_mask,
        query_inputs=query_inputs,
    )

    assert encoded.shape == (2, 32)
    assert torch.isfinite(encoded).all()


def test_auxiliary_support_views_remain_leave_one_out_and_task_local() -> None:
    dataset = _dataset_shell(max_examples=2)
    inputs = np.repeat(np.arange(6, dtype=np.uint8)[:, None], 9, axis=1)
    labels = inputs + 4
    context = dataset._support_context_from_batch(
        inputs,
        labels,
        np.asarray([7, 7, 7, 8, 8, 8], dtype=np.int32),
        max_examples=2,
        rng=np.random.Generator(np.random.Philox(seed=123)),
        prefix="support_aux_a_",
    )

    assert context["support_aux_a_mask"].sum(axis=1).tolist() == [2] * 6
    for row in range(6):
        seen = context["support_aux_a_inputs"][
            row, context["support_aux_a_mask"][row], 0
        ]
        assert row not in seen.tolist()
        expected_family = {0, 1, 2} if row < 3 else {3, 4, 5}
        assert set(seen.tolist()).issubset(expected_family - {row})
