import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_nvarc_qwen2b_taskid_continue as trainer  # noqa: E402


def test_parse_puzzle_name_separates_stable_family_and_view() -> None:
    assert trainer.parse_puzzle_name("nvarc_training-00576224_025d127b-023") == (
        "nvarc_training-00576224_025d127b",
        23,
    )
    with pytest.raises(ValueError, match="numeric augmentation suffix"):
        trainer.parse_puzzle_name("missing-view")
    assert trainer.parse_puzzle_name("re_arc_eval-family-000123-07") == (
        "re_arc_eval-family-000123",
        7,
    )
    assert trainer.parse_puzzle_name("code_offspring-family-000123") == (
        "code_offspring-family-000123",
        0,
    )


def test_sample_coordinates_are_stateless_and_resume_exact() -> None:
    whole = [trainer.sample_coordinates(42, ordinal, 1000) for ordinal in range(16)]
    resumed = [trainer.sample_coordinates(42, ordinal, 1000) for ordinal in range(8, 16)]
    assert whole[8:] == resumed
    assert whole == [trainer.sample_coordinates(42, ordinal, 1000) for ordinal in range(16)]
    assert whole != [trainer.sample_coordinates(43, ordinal, 1000) for ordinal in range(16)]


def test_sample_batch_groups_support_pairs_under_one_augmentation_id() -> None:
    rows, selectors = trainer.sample_batch_coordinates(42, 3, 8, 1000, 4)

    assert len(rows) == len(selectors) == 8
    assert rows[:4] == [rows[0]] * 4
    assert rows[4:] == [rows[4]] * 4
    assert selectors[:4] == list(range(selectors[0], selectors[0] + 4))
    assert selectors[4:] == list(range(selectors[4], selectors[4] + 4))
    with pytest.raises(ValueError, match="divisible"):
        trainer.sample_batch_coordinates(42, 0, 7, 1000, 4)


def test_fixed_capacity_batch_cycles_known_long_rows() -> None:
    rows, selectors = trainer.fixed_batch_coordinates(1, 8, 4, [10, 20, 30])

    assert rows == [30, 30, 30, 30, 10, 10, 10, 10]
    assert selectors == [0, 1, 2, 3, 0, 1, 2, 3]


def test_alternating_pairs_rejects_malformed_episode() -> None:
    messages = [
        {"role": "user", "content": "12"},
        {"role": "assistant", "content": "21"},
        {"role": "user", "content": "34"},
        {"role": "assistant", "content": "43"},
    ]
    assert trainer.alternating_pairs(messages) == [("12", "21"), ("34", "43")]
    with pytest.raises(ValueError, match="alternating"):
        trainer.alternating_pairs([messages[1], messages[0]])


def test_zero_initialized_conditioning_preserves_embeddings_exactly() -> None:
    module = trainer.FactorizedFamilyViewEmbedding(
        families=3, augmentations=5, id_dim=3, virtual_tokens=2, hidden_size=4
    )
    tokens = torch.randn(2, 5, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    ids = module(torch.tensor([0, 2]), torch.tensor([1, 0]))
    conditioned = trainer.add_conditioning(tokens, mask, ids)

    assert torch.equal(conditioned, tokens)
    assert module.family.sparse is True
    assert module.augmentation.sparse is True


def test_sparse_ids_receive_gradient_through_nonzero_projection() -> None:
    module = trainer.FactorizedFamilyViewEmbedding(
        families=3, augmentations=5, id_dim=3, virtual_tokens=1, hidden_size=4
    )
    output = module(torch.tensor([1]), torch.tensor([4]))
    output.sum().backward()

    assert module.family.weight.grad is not None
    assert module.augmentation.weight.grad is not None
    assert module.family.weight.grad.coalesce().indices().tolist() == [[1]]
    assert module.augmentation.weight.grad.coalesce().indices().tolist() == [[4]]


def test_lr_schedule_warms_up_then_decays() -> None:
    assert trainer.lr_multiplier(0, warmup_steps=2, total_steps=10) == pytest.approx(0.5)
    assert trainer.lr_multiplier(1, warmup_steps=2, total_steps=10) == pytest.approx(1.0)
    assert trainer.lr_multiplier(10, warmup_steps=2, total_steps=10) == pytest.approx(0.0)


def test_cumulative_training_stats_survive_resume_boundaries() -> None:
    first = trainer.cumulative_training_stats({}, [4.0, 2.0], 100, 5.0)
    resumed = trainer.cumulative_training_stats(first, [1.0], 75, 3.0)

    assert resumed["loss_count_total"] == 3
    assert resumed["loss_sum_total"] == 7.0
    assert resumed["initial_loss_total"] == 4.0
    assert resumed["mean_loss_total"] == pytest.approx(7 / 3)
    assert resumed["last_20_mean_loss_total"] == pytest.approx(7 / 3)
    assert resumed["tokens_seen_total"] == 175
    assert resumed["elapsed_seconds_total"] == 8.0


def test_tree_manifest_detects_checkpoint_corruption(tmp_path: Path) -> None:
    (tmp_path / "payload.bin").write_bytes(b"good")
    trainer.atomic_json(tmp_path / "SHA256_MANIFEST.json", trainer.tree_manifest(tmp_path))
    trainer.verify_tree_manifest(tmp_path)

    (tmp_path / "payload.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint size mismatch"):
        trainer.verify_tree_manifest(tmp_path)


def test_tree_manifest_hashes_payload_and_excludes_its_own_receipt(tmp_path: Path) -> None:
    (tmp_path / "weights.bin").write_bytes(b"weights")
    (tmp_path / "SHA256_MANIFEST.json").write_text("stale\n", encoding="utf-8")

    manifest = trainer.tree_manifest(tmp_path)

    assert manifest == [
        {
            "path": "weights.bin",
            "bytes": 7,
            "sha256": "9a129038d9a00aed0cf6a7ea059ca50a813449061ab87848cf1a13eafdf33b2c",
        }
    ]


def write_checkpoint(root: Path, step: int, payload: bytes = b"state") -> Path:
    checkpoint = root / f"checkpoint-step-{step:08d}"
    checkpoint.mkdir()
    (checkpoint / "payload.bin").write_bytes(payload)
    trainer.atomic_json(checkpoint / "trainer_state.json", {"step": step})
    trainer.atomic_json(
        checkpoint / "SHA256_MANIFEST.json", trainer.tree_manifest(checkpoint)
    )
    return checkpoint


def test_resume_adopts_hash_verified_checkpoint_committed_after_marker(tmp_path: Path) -> None:
    older = write_checkpoint(tmp_path, 500)
    newer = write_checkpoint(tmp_path, 1000)
    trainer.atomic_json(
        tmp_path / "latest_checkpoint.json", {"path": str(older), "step": 500}
    )

    checkpoint, step = trainer.resolve_resume(tmp_path, enabled=True)

    assert checkpoint == newer.resolve()
    assert step == 1000
    marker = json.loads((tmp_path / "latest_checkpoint.json").read_text())
    assert marker == {
        "path": str(newer.resolve()),
        "step": 1000,
        "recovered_after_checkpoint_commit": True,
    }


def test_resume_fails_closed_on_corrupt_newer_committed_checkpoint(tmp_path: Path) -> None:
    older = write_checkpoint(tmp_path, 500)
    newer = write_checkpoint(tmp_path, 1000)
    trainer.atomic_json(
        tmp_path / "latest_checkpoint.json", {"path": str(older), "step": 500}
    )
    (newer / "payload.bin").write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="checkpoint size mismatch"):
        trainer.resolve_resume(tmp_path, enabled=True)


def test_resume_rejects_checkpoint_outside_run_root(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    outside = write_checkpoint(tmp_path, 500)
    trainer.atomic_json(
        run_root / "latest_checkpoint.json", {"path": str(outside), "step": 500}
    )

    with pytest.raises(ValueError, match="outside its run directory"):
        trainer.resolve_resume(run_root, enabled=True)


def test_scan_data_hashes_each_selected_shard(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    shard = tmp_path / "data.parquet"
    pq.write_table(
        pa.table({"puzzle_name": ["nvarc_training-family-0", "nvarc_training-family-1"]}),
        shard,
    )

    scan = trainer.scan_data([shard])

    assert scan["row_count"] == 2
    assert scan["files"] == [
        {
            "path": str(shard.resolve()),
            "bytes": shard.stat().st_size,
            "rows": 2,
            "sha256": trainer.sha256(shard),
        }
    ]
