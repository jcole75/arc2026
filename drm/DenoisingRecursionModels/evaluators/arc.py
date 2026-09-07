from typing import Dict, Sequence, Optional, Any, List, Tuple
import os
import json
import shutil
import hashlib
import math
import statistics

import torch
import numpy as np
from numba import njit
import torch.distributed as dist

from dataset.build_arc_dataset import (
    arc_grid_to_np,
    grid_hash,
    inverse_aug,
    inverse_aug_content_logits,
)
from dataset.common import PuzzleDatasetMetadata
from evaluators.candidate_reranker import score_basic_structure_features
from models.grid_features.arc_features import extract_features

@njit
def _crop(grid: np.ndarray):
    """Find maximum-sized rectangle without any EOS token inside. """
    grid_side = int(math.sqrt(grid.size))
    if grid_side * grid_side != grid.size:
        raise ValueError("ARC token canvas must be square")
    grid = grid.reshape(grid_side, grid_side)

    max_area = 0
    max_size = (0, 0)
    nr, nc = grid.shape

    num_c = nc
    for num_r in range(1, nr + 1):
        # Scan for maximum c
        for c in range(1, num_c + 1):
            x = grid[num_r - 1, c - 1]
            if (x < 2) | (x > 11):
                num_c = c - 1
                break

        area = num_r * num_c
        if area > max_area:
            max_area = area
            max_size = (num_r, num_c)

    return (grid[:max_size[0], :max_size[1]] - 2).astype(np.uint8)


def _crop_translated(grid: np.ndarray) -> np.ndarray:
    """Decode one rectangular ARC grid at an arbitrary canvas offset."""

    canvas = np.asarray(grid).reshape(30, 30)
    valid = (canvas >= 2) & (canvas <= 11)
    if not valid.any():
        return np.zeros((0, 0), dtype=np.uint8)
    rows, columns = np.where(valid)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(columns.min()), int(columns.max()) + 1
    cropped = canvas[r0:r1, c0:c1]
    if not np.all((cropped >= 2) & (cropped <= 11)):
        return np.zeros((0, 0), dtype=np.uint8)
    return (cropped - 2).astype(np.uint8)


class ARC:
    required_outputs = {"inputs", "puzzle_identifiers", "q_halt_logits", "preds"}

    def __init__(self, data_path: str,
        eval_metadata: PuzzleDatasetMetadata,
        submission_K: int = 2,
        pass_Ks: Sequence[int] = (1, 2, 5, 10, 100, 1000),
        aggregated_voting: bool = True,
        candidate_ranking: str = "votes",
        candidate_diversity_weight: float = 0.25,
        include_intermediate_candidates: bool = False,
        save_view_diagnostics: bool = False,
        save_support_view_outcomes: bool = False,
        task_group_prefixes: Optional[Dict[str, str]] = None):
        super().__init__()
        self.pass_Ks = pass_Ks
        self.submission_K = submission_K
        self.aggregated_voting = aggregated_voting
        if candidate_ranking not in {
            "votes",
            "mean_score",
            "mean_score_diverse",
            "structure_critic",
            "structure_critic_ensemble",
            "view_product",
        }:
            raise ValueError(
                "candidate_ranking must be 'votes', 'mean_score', or "
                "'mean_score_diverse', 'structure_critic', or "
                "'structure_critic_ensemble', or 'view_product'"
            )
        self.candidate_ranking = candidate_ranking
        self.candidate_diversity_weight = float(candidate_diversity_weight)
        self.include_intermediate_candidates = bool(include_intermediate_candidates)
        self.save_view_diagnostics = bool(save_view_diagnostics)
        self.save_support_view_outcomes = bool(save_support_view_outcomes)
        if self.save_support_view_outcomes and not self.save_view_diagnostics:
            raise ValueError(
                "save_support_view_outcomes requires save_view_diagnostics"
            )
        self.requires_trajectories = self.include_intermediate_candidates
        if self.include_intermediate_candidates and candidate_ranking in {
            "structure_critic",
            "structure_critic_ensemble",
        }:
            raise ValueError(
                "intermediate candidates do not have structure-critic scores"
            )
        self.required_outputs = set(type(self).required_outputs)
        if self.save_support_view_outcomes:
            self.required_outputs.add("labels")
        if candidate_ranking in {"structure_critic", "structure_critic_ensemble"}:
            self.required_outputs.add("basic_structure_predictions")
        if candidate_ranking == "view_product":
            self.required_outputs.add("logits")
        self._structure_member_count: Optional[int] = None
        self.task_group_prefixes = task_group_prefixes or {}
        self.blank_identifier_id = eval_metadata.blank_identifier_id

        (
            self.identifier_map,
            self.test_puzzles,
            self.query_labels_available,
        ) = self._load_data_contract(data_path)
        self._validate_identifier_contract(data_path, eval_metadata)
        if self.save_support_view_outcomes and not self.query_labels_available:
            raise ValueError(
                "support-view correctness diagnostics require real query labels"
            )
        self._query_input_hashes = {
            name: {
                grid_hash(arc_grid_to_np(pair["input"]))
                for pair in puzzle["test"]
            }
            for name, puzzle in self.test_puzzles.items()
        }

        # States
        self._local_hmap = {}
        self._local_preds = {}
        # Optional raw, label-free records retain which augmented view emitted
        # each candidate.  Normal candidate diagnostics intentionally aggregate
        # this dimension away, which makes equal-NFE adaptive-search and
        # support-calibrated view-ranking replays impossible after the GPU run.
        self._local_view_records = {}
        # Shape-conditioned sums of canonical color log probabilities.  These
        # are compact enough to gather at the end of evaluation and avoid ever
        # persisting a full 30x30xV logit canvas per AIRV view.
        self._local_view_products = {}
        self._local_trajectories = {}
        self._trajectory_spool_dir: Optional[str] = None
        self._trajectory_spool_rank_dir: Optional[str] = None
        self._trajectory_spool_batch_index = 0

    @staticmethod
    def _load_data_contract(
        data_path: str,
    ) -> Tuple[List[str], Dict[str, Any], bool]:
        with open(
            os.path.join(data_path, "identifiers.json"),
            "r",
            encoding="utf-8",
        ) as handle:
            identifiers = json.load(handle)
        with open(
            os.path.join(data_path, "test_puzzles.json"),
            "r",
            encoding="utf-8",
        ) as handle:
            test_puzzles = json.load(handle)
        if not isinstance(identifiers, list) or not all(
            isinstance(identifier, str) for identifier in identifiers
        ):
            raise ValueError("ARC identifiers.json must contain a string list")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("ARC identifiers.json contains duplicate identifiers")
        if not isinstance(test_puzzles, dict) or not test_puzzles:
            raise ValueError("ARC test_puzzles.json must contain a nonempty object")

        query_labels_available = True
        manifest_path = os.path.join(
            data_path, "submission_dataset_manifest.json"
        )
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if not isinstance(manifest, dict):
                raise ValueError("ARC submission dataset manifest must be an object")
            if (
                manifest.get("kind") == "drm-arc-challenge-only"
                and "query_labels_available" not in manifest
            ):
                raise ValueError(
                    "challenge-only ARC manifest omits query_labels_available"
                )
            query_labels_available = manifest.get(
                "query_labels_available", True
            )
            if not isinstance(query_labels_available, bool):
                raise ValueError(
                    "ARC query_labels_available manifest field must be boolean"
                )
        return identifiers, test_puzzles, query_labels_available

    @staticmethod
    def _active_evaluation_identifier_ids(
        data_path: str,
        eval_metadata: PuzzleDatasetMetadata,
    ) -> Optional[set[int]]:
        """Return IDs present in the test split when serialized arrays exist.

        A transductive dataset may intentionally share one global identifier
        table between a broad training pool and a smaller evaluation subset.
        Training-only identifiers need not resolve to query tasks, but every ID
        actually present in the test arrays still must.
        """

        set_names = getattr(eval_metadata, "sets", None)
        if not set_names:
            return None
        active: set[int] = set()
        for set_name in set_names:
            path = os.path.join(
                data_path,
                "test",
                f"{set_name}__puzzle_identifiers.npy",
            )
            if not os.path.isfile(path):
                return None
            active.update(int(value) for value in np.load(path, mmap_mode="r"))
        return active

    def _validate_identifier_contract(
        self,
        data_path: str,
        eval_metadata: PuzzleDatasetMetadata,
    ) -> None:
        blank_identifier_id = eval_metadata.blank_identifier_id
        if (
            not isinstance(blank_identifier_id, int)
            or isinstance(blank_identifier_id, bool)
            or not 0 <= blank_identifier_id < len(self.identifier_map)
        ):
            raise ValueError("ARC blank identifier is outside identifiers.json")
        expected_count = getattr(
            eval_metadata, "num_puzzle_identifiers", None
        )
        if expected_count is not None and int(expected_count) != len(
            self.identifier_map
        ):
            raise ValueError(
                "ARC evaluator identifier count disagrees with dataset metadata"
            )
        active_ids = self._active_evaluation_identifier_ids(
            data_path, eval_metadata
        )
        identifiers_to_validate = (
            range(len(self.identifier_map)) if active_ids is None else active_ids
        )
        for identifier_id in identifiers_to_validate:
            if not 0 <= identifier_id < len(self.identifier_map):
                raise ValueError(
                    "ARC test split contains an identifier outside identifiers.json"
                )
            if identifier_id == blank_identifier_id:
                continue
            identifier = self.identifier_map[identifier_id]
            original_name, _inverse_fn = inverse_aug(identifier)
            if original_name not in self.test_puzzles:
                raise ValueError(
                    "ARC identifier resolves outside the query contract: "
                    f"{identifier!r} -> {original_name!r}"
                )

    def rebind_data_path(
        self, data_path: str, eval_metadata: PuzzleDatasetMetadata
    ) -> None:
        """Rebind view identifiers while retaining an ensemble candidate pool."""

        identifiers, test_puzzles, query_labels_available = (
            self._load_data_contract(data_path)
        )
        if eval_metadata.blank_identifier_id != self.blank_identifier_id:
            raise ValueError(
                "rebound ARC dataset changes the blank identifier contract"
            )
        if test_puzzles != self.test_puzzles:
            raise ValueError("rebound ARC dataset changes the query contract")
        if query_labels_available != self.query_labels_available:
            raise ValueError(
                "rebound ARC dataset changes query-label availability"
            )
        self.identifier_map = identifiers
        self._validate_identifier_contract(data_path, eval_metadata)

    def _task_group(self, name: str) -> Optional[str]:
        matches = [
            group_name
            for group_name, prefix in self.task_group_prefixes.items()
            if name.startswith(prefix)
        ]
        if len(matches) > 1:
            raise ValueError(f"Task {name!r} matches multiple ARC task groups: {matches}")
        return matches[0] if matches else None

    @staticmethod
    def _rank_prediction_candidates(
        candidates: Sequence[Tuple[Any, Sequence[float]]],
        mode: str,
    ) -> List[Tuple[Any, Sequence[float]]]:
        if mode == "votes":
            key = lambda item: (item[1][0], item[1][1])
        elif mode in {"mean_score", "mean_score_diverse"}:
            key = lambda item: (item[1][1], item[1][0])
        elif mode == "view_product":
            key = lambda item: (item[1][0], item[1][1])
        elif mode in {"structure_critic", "structure_critic_ensemble"}:
            key = lambda item: (item[1][2], item[1][1], item[1][0])
        else:
            raise ValueError(f"unsupported candidate ranking mode: {mode}")
        return sorted(candidates, key=key, reverse=True)

    @staticmethod
    def _promote_diverse_second(
        candidates: Sequence[Tuple[Any, Sequence[float]]],
        grids: Dict[Any, np.ndarray],
        diversity_weight: float,
    ) -> List[Tuple[Any, Sequence[float]]]:
        ranked = list(candidates)
        if len(ranked) < 3 or ranked[0][0] not in grids:
            return ranked
        first_grid = np.asarray(grids[ranked[0][0]])

        def second_score(item: Tuple[Any, Sequence[float]]) -> float:
            candidate_hash, stats = item
            if candidate_hash not in grids:
                distance = 0.0
            else:
                grid = np.asarray(grids[candidate_hash])
                distance = (
                    1.0
                    if grid.shape != first_grid.shape
                    else float(np.mean(grid != first_grid))
                )
            return float(stats[1]) + diversity_weight * distance

        second_index = max(
            range(1, len(ranked)),
            key=lambda index: second_score(ranked[index]),
        )
        ranked.insert(1, ranked.pop(second_index))
        return ranked

    @staticmethod
    def _candidate_diagnostic(
        *,
        name: str,
        task_group: Optional[str],
        query_index: int,
        ranked_candidates: Sequence[Tuple[Any, Sequence[float]]],
        label_hash: Optional[Any],
        limit: int,
        input_hash: Optional[Any] = None,
        include_source_stats: bool = False,
        candidate_sources: Optional[Dict[Any, str]] = None,
    ) -> Dict[str, Any]:
        correct_rank = (
            next(
                (
                    rank_index
                    for rank_index, (candidate_hash, _stats) in enumerate(
                        ranked_candidates, start=1
                    )
                    if candidate_hash == label_hash
                ),
                None,
            )
            if label_hash is not None
            else None
        )
        diagnostic = {
            "task_name": name,
            "task_group": task_group,
            "query_index": query_index,
            "input_hash": None if input_hash is None else str(input_hash),
            "candidate_count": len(ranked_candidates),
            "correct_rank": correct_rank,
            "ranked_candidates": [
                {
                    "rank": rank_index,
                    "prediction_hash": str(candidate_hash),
                    "vote_count": int(stats[0]),
                    "mean_score": float(stats[1]),
                    "is_correct": (
                        candidate_hash == label_hash
                        if label_hash is not None
                        else None
                    ),
                }
                for rank_index, (candidate_hash, stats) in enumerate(
                    ranked_candidates[:limit], start=1
                )
            ],
        }
        for candidate, (candidate_hash, stats) in zip(
            diagnostic["ranked_candidates"], ranked_candidates[:limit]
        ):
            if candidate_sources is not None:
                candidate["candidate_source"] = candidate_sources.get(
                    candidate_hash,
                    "independent_view",
                )
            if len(stats) > 2:
                candidate["structure_score"] = float(stats[2])
            if len(stats) > 4:
                if include_source_stats:
                    candidate["final_vote_count"] = int(stats[4])
                    candidate["final_mean_score"] = (
                        float(stats[5]) / float(stats[4])
                        if stats[4] > 0
                        else float("-inf")
                    )
                else:
                    candidate["structure_member_scores"] = [
                        float(value) for value in stats[4:]
                    ]
        return diagnostic

    def _trajectory_has_predictions(self, trajectory: Dict[str, Any]) -> bool:
        predictions = trajectory.get("predictions")
        if predictions is None:
            return False
        if isinstance(predictions, torch.Tensor):
            return predictions.shape[0] > 0
        return len(predictions) > 0

    def begin_eval(self):
        if not self.aggregated_voting:
            self._local_hmap = {}
            self._local_preds = {}
            self._local_view_records = {}
            self._local_view_products = {}
        # Trajectory metadata must be per-eval because curated trajectory files
        # are cleaned up after each evaluator result().
        self._local_trajectories = {}
        self._structure_member_count = None
        self._trajectory_spool_batch_index = 0
        if self._trajectory_spool_rank_dir is not None:
            shutil.rmtree(self._trajectory_spool_rank_dir, ignore_errors=True)
            os.makedirs(self._trajectory_spool_rank_dir, exist_ok=True)

    def set_trajectory_spool_dir(self, spool_dir: Optional[str], rank: int):
        self._trajectory_spool_dir = spool_dir
        self._trajectory_spool_rank_dir = None
        self._trajectory_spool_batch_index = 0
        if spool_dir is None:
            return
        self._trajectory_spool_rank_dir = os.path.join(spool_dir, f"rank_{rank}")
        shutil.rmtree(self._trajectory_spool_rank_dir, ignore_errors=True)
        os.makedirs(self._trajectory_spool_rank_dir, exist_ok=True)

    def _trajectory_key_info(self, trajectory: Dict[str, Any]):
        identifier = trajectory["puzzle_identifier"]
        if isinstance(identifier, torch.Tensor):
            identifier = int(identifier.item())

        name = self.identifier_map[identifier]
        orig_name, inverse_fn = inverse_aug(name)

        input_grid = inverse_fn(_crop(trajectory["inputs"].numpy()))
        input_hash = grid_hash(input_grid)

        final_pred = trajectory["predictions"][-1]
        final_pred_grid = inverse_fn(_crop(final_pred.numpy()))
        pred_hash = grid_hash(final_pred_grid)
        return orig_name, input_hash, pred_hash

    def update_trajectory_batch(self, trajectories: List[Dict[str, Any]]):
        if self.include_intermediate_candidates:
            for trajectory in trajectories:
                self._update_intermediate_candidates(trajectory)
        if self._trajectory_spool_rank_dir is not None:
            self._spool_trajectory_batch(trajectories)
            return

        for trajectory in trajectories:
            if not self._trajectory_has_predictions(trajectory):
                continue

            orig_name, input_hash, pred_hash = self._trajectory_key_info(trajectory)
            final_q = 0.0
            if len(trajectory["q_halt_probs"]):
                q_value = trajectory["q_halt_probs"][-1]
                if isinstance(q_value, torch.Tensor):
                    final_q = float(q_value.item())
                else:
                    final_q = float(q_value)

            self._local_trajectories.setdefault(orig_name, {})
            self._local_trajectories[orig_name].setdefault(input_hash, {})
            existing_entry = self._local_trajectories[orig_name][input_hash].get(pred_hash)
            candidate_entry = {
                "pred_hash": pred_hash,
                "final_q": final_q,
                "trajectory": self._compact_trajectory_for_storage(trajectory),
            }
            if existing_entry is None or self._trajectory_entry_sort_key(candidate_entry) > self._trajectory_entry_sort_key(existing_entry):
                self._local_trajectories[orig_name][input_hash][pred_hash] = candidate_entry

    def _update_intermediate_candidates(self, trajectory: Dict[str, Any]) -> None:
        """Add pre-final denoising grids to the normal ARC candidate pool."""
        if not self._trajectory_has_predictions(trajectory):
            return
        identifier = trajectory["puzzle_identifier"]
        if isinstance(identifier, torch.Tensor):
            identifier = int(identifier.item())
        if identifier == self.blank_identifier_id:
            return

        name = self.identifier_map[identifier]
        orig_name, inverse_fn = inverse_aug(name)
        raw_input = _crop(trajectory["inputs"].numpy())
        input_hash = grid_hash(inverse_fn(raw_input))
        predictions = trajectory["predictions"]
        q_values = trajectory.get("q_halt_probs", [])

        # update_batch() has already inserted the final grid, so exclude it
        # here to avoid giving final states an artificial second vote.
        trajectory_candidates: Dict[Any, Tuple[np.ndarray, float]] = {}
        for step_index, prediction in enumerate(predictions[:-1]):
            raw_prediction = _crop(prediction.numpy())
            candidate = inverse_fn(raw_prediction)
            if not np.all((candidate >= 0) & (candidate <= 9)):
                continue
            candidate_hash = grid_hash(candidate)
            score = (
                float(q_values[step_index])
                if step_index < len(q_values)
                else 0.0
            )
            existing = trajectory_candidates.get(candidate_hash)
            if existing is None or score > existing[1]:
                trajectory_candidates[candidate_hash] = (candidate, score)

        for candidate_hash, (candidate, score) in trajectory_candidates.items():
            self._local_hmap[candidate_hash] = candidate
            self._local_preds.setdefault(orig_name, {})
            self._local_preds[orig_name].setdefault(input_hash, {})
            stats = self._local_preds[orig_name][input_hash].setdefault(
                candidate_hash,
                [0, 0.0, 0.0, 0.0, 0, 0.0],
            )
            if len(stats) != 6:
                raise ValueError(
                    "intermediate candidate stats are incompatible with the ranking mode"
                )
            stats[0] += 1
            stats[1] += score

    def _spool_trajectory_batch(self, trajectories: List[Dict[str, Any]]):
        if self._trajectory_spool_rank_dir is None:
            return

        for trajectory in trajectories:
            if not self._trajectory_has_predictions(trajectory):
                continue

            orig_name, input_hash, pred_hash = self._trajectory_key_info(trajectory)
            final_q = 0.0
            if len(trajectory["q_halt_probs"]):
                q_value = trajectory["q_halt_probs"][-1]
                if isinstance(q_value, torch.Tensor):
                    final_q = float(q_value.item())
                else:
                    final_q = float(q_value)

            compact = self._compact_trajectory_for_storage(trajectory)
            candidate_entry = {
                "pred_hash": pred_hash,
                "final_q": final_q,
                "is_final_correct": compact.get("is_final_correct", False),
                "is_any_step_correct": compact.get("is_any_step_correct", False),
                "first_correct_step": compact.get("first_correct_step"),
                "num_inference_steps": compact.get("num_inference_steps", 0),
            }

            self._local_trajectories.setdefault(orig_name, {})
            self._local_trajectories[orig_name].setdefault(input_hash, {})
            existing_entry = self._local_trajectories[orig_name][input_hash].get(pred_hash)
            if existing_entry is not None and self._trajectory_entry_sort_key(candidate_entry) <= self._trajectory_entry_sort_key(existing_entry):
                continue

            path = self._spooled_trajectory_path(orig_name, input_hash, pred_hash)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(compact, path)
            candidate_entry["path"] = path
            self._local_trajectories[orig_name][input_hash][pred_hash] = candidate_entry

    def _trajectory_entry_sort_key(self, entry: Dict[str, Any]):
        if not self.query_labels_available:
            return (entry.get("final_q", 0.0),)
        trajectory = entry.get("trajectory")
        if trajectory is None:
            return (
                entry.get("is_final_correct", False),
                entry.get("is_any_step_correct", False),
                entry.get("final_q", 0.0),
            )
        return (
            trajectory.get("is_final_correct", False),
            trajectory.get("is_any_step_correct", False),
            entry["final_q"],
        )

    def _compact_trajectory_for_storage(self, trajectory: Dict[str, Any]) -> Dict[str, Any]:
        compact = dict(trajectory)
        for key in list(compact.keys()):
            if key.startswith("prediction_") and key[len("prediction_"):].isdigit():
                del compact[key]
                continue
            if key.startswith("q_") and key[len("q_"):].isdigit():
                del compact[key]
        if not self.query_labels_available:
            for key in (
                "labels",
                "is_final_correct",
                "is_any_step_correct",
                "correct_steps",
                "first_correct_step",
            ):
                compact.pop(key, None)
            compact["query_labels_available"] = False
        return compact

    def _trajectory_entries_for_input(self, local_trajectories: Dict[str, Any], name: str, input_hash: int):
        stored = local_trajectories.get(name, {}).get(input_hash, {})
        if isinstance(stored, dict):
            return list(stored.values())
        return stored

    def _prediction_stats_for_input(self, local_preds: Dict[str, Any], name: str, input_hash: int):
        stored = local_preds.get(name, {}).get(input_hash, {})
        if isinstance(stored, dict):
            return stored.items()
        return stored

    def _record_view_prediction(
        self,
        *,
        task_name: str,
        input_hash: Any,
        puzzle_identifier: int,
        view_name: str,
        prediction_hash: Any,
        generator_score: float,
        support_outcome: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Retain one raw inference view without consulting its query label."""

        if not self.save_view_diagnostics:
            return
        task_records = self._local_view_records.setdefault(task_name, {})
        record = {
            "puzzle_identifier": int(puzzle_identifier),
            "view_name": str(view_name),
            "prediction_hash": str(prediction_hash),
            "generator_score": float(generator_score),
        }
        if support_outcome is not None:
            record["support_outcome"] = support_outcome
        task_records.setdefault(input_hash, []).append(record)

    def _record_view_product(
        self,
        *,
        task_name: str,
        input_hash: Any,
        view_name: str,
        raw_prediction: np.ndarray,
        logits: np.ndarray,
        generator_score: float,
    ) -> None:
        """Accumulate one shape-conditioned view in the canonical ARC frame."""

        if self.candidate_ranking != "view_product":
            return
        height, width = raw_prediction.shape
        if height == 0 or width == 0:
            return
        canvas_logits = np.asarray(logits)
        if canvas_logits.ndim != 2 or canvas_logits.shape[0] != 30 * 30:
            raise ValueError("view-product logits must have shape [900, vocab]")
        content_logits = canvas_logits.reshape(30, 30, -1)[:height, :width]
        original_name, canonical_logits = inverse_aug_content_logits(
            view_name,
            content_logits,
        )
        if original_name != task_name:
            raise ValueError("view-product augmentation name changed task identity")
        color_logits = canonical_logits[..., 2:12].astype(np.float64, copy=False)
        max_logits = color_logits.max(axis=-1, keepdims=True)
        log_normalizer = max_logits + np.log(
            np.exp(color_logits - max_logits).sum(axis=-1, keepdims=True)
        )
        log_probabilities = color_logits - log_normalizer
        shape = tuple(int(value) for value in log_probabilities.shape[:2])
        task_products = self._local_view_products.setdefault(task_name, {})
        input_products = task_products.setdefault(input_hash, {})
        entry = input_products.get(shape)
        if entry is None:
            input_products[shape] = {
                "log_prob_sum": log_probabilities,
                "count": 1,
                "score_sum": float(generator_score),
            }
            return
        if entry["log_prob_sum"].shape != log_probabilities.shape:
            raise ValueError("view-product shape bucket changed tensor dimensions")
        entry["log_prob_sum"] += log_probabilities
        entry["count"] += 1
        entry["score_sum"] += float(generator_score)

    @staticmethod
    def _view_product_candidates_for_input(
        global_hmap_preds: Sequence[Tuple[Any, ...]],
        task_name: str,
        input_hash: Any,
    ) -> Tuple[List[Tuple[Any, List[float]]], Dict[Any, np.ndarray]]:
        """Create one geometric-product candidate per canonical shape bucket."""

        combined: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for gathered in global_hmap_preds:
            local_products = gathered[4] if len(gathered) >= 5 else {}
            for shape, entry in (
                local_products.get(task_name, {}).get(input_hash, {}).items()
            ):
                aggregate = combined.get(shape)
                if aggregate is None:
                    combined[shape] = {
                        "log_prob_sum": np.asarray(entry["log_prob_sum"]).copy(),
                        "count": int(entry["count"]),
                        "score_sum": float(entry["score_sum"]),
                    }
                    continue
                aggregate["log_prob_sum"] += np.asarray(entry["log_prob_sum"])
                aggregate["count"] += int(entry["count"])
                aggregate["score_sum"] += float(entry["score_sum"])

        candidates: List[Tuple[Any, List[float]]] = []
        grids: Dict[Any, np.ndarray] = {}
        for entry in combined.values():
            grid = np.asarray(entry["log_prob_sum"]).argmax(axis=-1).astype(np.uint8)
            candidate_hash = grid_hash(grid)
            grids[candidate_hash] = grid
            count = int(entry["count"])
            candidates.append(
                (
                    candidate_hash,
                    [count, float(entry["score_sum"]) / count, 0.0, 0],
                )
            )
        return ARC._rank_prediction_candidates(candidates, "view_product"), grids

    @staticmethod
    def _view_diagnostics_payload(
        global_hmap_preds: Sequence[Tuple[Any, ...]],
    ) -> Dict[str, Any]:
        """Flatten gathered raw-view provenance into a deterministic artifact."""

        records: List[Dict[str, Any]] = []
        for gathered in global_hmap_preds:
            local_view_records = gathered[3]
            for task_name, by_input in local_view_records.items():
                for input_hash, view_records in by_input.items():
                    for record in view_records:
                        records.append(
                            {
                                "task_name": str(task_name),
                                "input_hash": str(input_hash),
                                **record,
                            }
                        )
        records.sort(
            key=lambda record: (
                record["task_name"],
                record["input_hash"],
                record["puzzle_identifier"],
                record["prediction_hash"],
                record["generator_score"],
            )
        )
        return {
            "format_version": 1,
            "contains_query_labels": False,
            "contains_support_outcomes": any(
                "support_outcome" in record for record in records
            ),
            "ranking_applied": False,
            "record_count": len(records),
            "records": records,
        }

    def _spooled_trajectory_path(self, orig_name: str, input_hash: int, pred_hash: int) -> str:
        assert self._trajectory_spool_rank_dir is not None
        task_hash = hashlib.sha1(orig_name.encode("utf-8")).hexdigest()[:16]
        return os.path.join(
            self._trajectory_spool_rank_dir,
            f"task_{task_hash}",
            f"input_{input_hash}",
            f"pred_{pred_hash}.pt",
        )

    def _load_trajectory_entry(self, entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if entry is None:
            return None
        if "trajectory" in entry:
            return entry["trajectory"]
        path = entry.get("path")
        if path is None:
            return None
        return torch.load(path, map_location="cpu")

    def _choose_representative_trajectory_entry(self, entries: List[Dict[str, Any]], pred_hash: int):
        candidates = [entry for entry in entries if entry["pred_hash"] == pred_hash]
        if not candidates:
            return None
        candidates.sort(key=self._trajectory_entry_sort_key, reverse=True)
        return candidates[0]

    def _choose_debug_trajectory_entry(self, entries: List[Dict[str, Any]]):
        candidates = [
            entry
            for entry in entries
            if (
                entry.get("trajectory", entry).get("is_any_step_correct", False)
                and not entry.get("trajectory", entry).get("is_final_correct", False)
            )
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda entry: (
                entry.get("trajectory", entry).get("first_correct_step") is None,
                entry.get("trajectory", entry).get("first_correct_step") or 10**9,
                -entry.get("trajectory", entry).get("num_inference_steps", 0),
            )
        )
        return candidates[0]

    def _save_curated_trajectories(
        self,
        save_path: str,
        filename: str,
        payload: Dict[str, Any],
    ) -> None:
        trajectories_dir = os.path.join(os.path.dirname(os.path.dirname(save_path)), "trajectories")
        os.makedirs(trajectories_dir, exist_ok=True)
        with open(os.path.join(trajectories_dir, filename), "w", encoding="utf-8") as handle:
            json.dump(self._to_json_compatible(payload), handle)

    def _to_json_compatible(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            if value.ndim == 0:
                return value.item()
            return value.tolist()
        if isinstance(value, dict):
            return {k: self._to_json_compatible(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._to_json_compatible(v) for v in value]
        return value

    @staticmethod
    def _standardize_finite_scores(values: Sequence[float]) -> List[float]:
        finite = [float(value) for value in values if math.isfinite(float(value))]
        if not finite:
            return [-1.0 for _ in values]
        mean = statistics.fmean(finite)
        std = statistics.pstdev(finite) or 1.0
        finite_standardized = [(value - mean) / std for value in finite]
        nonfinite_floor = min(finite_standardized) - 1.0
        return [
            (float(value) - mean) / std
            if math.isfinite(float(value))
            else nonfinite_floor
            for value in values
        ]

    @classmethod
    def _finalize_structure_ensemble_stats(
        cls,
        candidates: List[Tuple[Any, List[float]]],
    ) -> None:
        """Replace raw per-view member sums with a standardized ensemble score."""
        if not candidates:
            return
        member_count = (len(candidates[0][1]) - 2) // 2
        if member_count < 2:
            raise ValueError(
                "structure_critic_ensemble requires at least two critic members"
            )
        member_means: List[List[float]] = []
        for _candidate_hash, stats in candidates:
            if len(stats) != 2 + 2 * member_count:
                raise ValueError("inconsistent structure-critic member counts")
            member_means.append(
                [
                    stats[2 + 2 * member] / stats[3 + 2 * member]
                    if stats[3 + 2 * member] > 0
                    else float("-inf")
                    for member in range(member_count)
                ]
            )

        standardized_by_member = [
            cls._standardize_finite_scores(
                [row[member] for row in member_means]
            )
            for member in range(member_count)
        ]
        for candidate_index, (_candidate_hash, stats) in enumerate(candidates):
            ensemble_score = statistics.fmean(
                scores[candidate_index] for scores in standardized_by_member
            )
            stats[:] = [
                stats[0],
                stats[1],
                ensemble_score,
                1.0,
                *member_means[candidate_index],
            ]

    def update_batch(self, batch: Dict[str, torch.Tensor], preds: Dict[str, torch.Tensor]):
        # Collect required outputs to CPU
        outputs = {}
        score_values = None
        structure_predictions = preds.get("basic_structure_predictions")

        for collection in (batch, preds):
            for k, v in collection.items():
                if k in self.required_outputs:
                    if k == "q_halt_logits":
                        score_values = v.to(torch.float64).sigmoid().cpu()
                    elif k == "basic_structure_predictions":
                        continue
                    elif k == "logits":
                        # NumPy cannot represent torch.bfloat16.  View-product
                        # mode is the only evaluator path that requests dense
                        # logits, so convert just this final readout tensor.
                        outputs[k] = v.to(torch.float32).cpu()
                    else:
                        outputs[k] = v.cpu()

        if score_values is None:
            if "q_continue_logits" in preds:
                score_values = (1.0 - preds["q_continue_logits"].to(torch.float64).sigmoid()).cpu()
            else:
                score_values = torch.ones(outputs["preds"].shape[0], dtype=torch.float64)

        # Remove padding from outputs
        mask = outputs["puzzle_identifiers"] != self.blank_identifier_id
        outputs = {k: v[mask] for k, v in outputs.items()}
        score_values = score_values[mask]
        structure_outputs = None
        if structure_predictions is not None:
            prediction_members = (
                [structure_predictions]
                if isinstance(structure_predictions, dict)
                else list(structure_predictions)
            )
            if self._structure_member_count is None:
                self._structure_member_count = len(prediction_members)
            elif self._structure_member_count != len(prediction_members):
                raise ValueError("structure-critic member count changed between batches")
            if (
                self.candidate_ranking == "structure_critic_ensemble"
                and len(prediction_members) < 2
            ):
                raise ValueError(
                    "structure_critic_ensemble requires at least two critic members"
                )
            structure_outputs = [
                {
                    key: value.detach().cpu()[mask]
                    for key, value in member.items()
                }
                for member in prediction_members
            ]

        # Get predictions
        for row_index, (identifier, input, pred, q) in enumerate(zip(outputs["puzzle_identifiers"].numpy(), outputs["inputs"].numpy(), outputs["preds"].numpy(), score_values.numpy())):
            name = self.identifier_map[identifier]
            orig_name, _inverse_fn = inverse_aug(name)

            if self.save_support_view_outcomes:
                raw_input = _crop_translated(input)
                raw_pred = _crop_translated(pred)
            else:
                raw_input = _crop(input)
                raw_pred = _crop(pred)
            input_hash = grid_hash(_inverse_fn(raw_input))

            support_outcome = None
            if self.save_support_view_outcomes:
                canonical_task_name = str(orig_name)
                if input_hash in self._query_input_hashes.get(
                    canonical_task_name, set()
                ):
                    raise ValueError(
                        "support-view outcome collection encountered an official "
                        f"query input for task {canonical_task_name!r}; rerun with "
                        "--split=train and a support-only dataset"
                    )
                raw_label = _crop_translated(outputs["labels"][row_index].numpy())
                label_tokens = outputs["labels"][row_index].numpy()
                valid_label = (label_tokens >= 2) & (label_tokens <= 11)
                cell_accuracy = (
                    float(np.mean(pred[valid_label] == label_tokens[valid_label]))
                    if valid_label.any()
                    else 0.0
                )
                shape_correct = raw_pred.shape == raw_label.shape
                support_outcome = {
                    "exact": bool(
                        shape_correct and np.array_equal(raw_pred, raw_label)
                    ),
                    "shape_correct": bool(shape_correct),
                    "cell_accuracy": cell_accuracy,
                    "valid_cells": int(valid_label.sum()),
                }

            structure_scores: List[Optional[float]] = []
            if structure_outputs is not None:
                try:
                    features = extract_features(raw_input, raw_pred)
                except ValueError:
                    structure_scores = [None for _ in structure_outputs]
                else:
                    for member in structure_outputs:
                        row_logits = {
                            key: value[row_index].numpy()
                            for key, value in member.items()
                        }
                        try:
                            structure_scores.append(
                                score_basic_structure_features(
                                    row_logits,
                                    features,
                                    generator_score=float(q),
                                ).total
                            )
                        except ValueError:
                            structure_scores.append(None)

            pred = _inverse_fn(raw_pred)
            assert np.all((pred >= 0) & (pred <= 9)), f"Puzzle {name}'s prediction out of 0-9 range."  # Sanity check

            if self.candidate_ranking == "view_product":
                self._record_view_product(
                    task_name=orig_name,
                    input_hash=input_hash,
                    view_name=name,
                    raw_prediction=raw_pred,
                    logits=outputs["logits"][row_index].numpy(),
                    generator_score=float(q),
                )

            # Store into local state
            pred_hash = grid_hash(pred)

            self._record_view_prediction(
                task_name=orig_name,
                input_hash=input_hash,
                puzzle_identifier=int(identifier),
                view_name=name,
                prediction_hash=pred_hash,
                generator_score=float(q),
                support_outcome=support_outcome,
            )

            self._local_hmap[pred_hash] = pred

            self._local_preds.setdefault(orig_name, {})
            self._local_preds[orig_name].setdefault(input_hash, {})
            structure_slots = max(1, len(structure_scores))
            empty_stats = [0, 0.0] + [
                0.0 for _ in range(2 * structure_slots)
            ]
            if self.include_intermediate_candidates:
                empty_stats.extend([0, 0.0])
            stats = self._local_preds[orig_name][input_hash].setdefault(
                pred_hash, empty_stats
            )
            if len(stats) != len(empty_stats):
                raise ValueError("structure-critic member count changed within a query")
            stats[0] += 1
            stats[1] += float(q)
            if self.include_intermediate_candidates:
                stats[-2] += 1
                stats[-1] += float(q)
            for member_index, structure_score in enumerate(structure_scores):
                if structure_score is not None and np.isfinite(structure_score):
                    stats[2 + 2 * member_index] += float(structure_score)
                    stats[3 + 2 * member_index] += 1

    def write_partial_submission(self, save_path: str) -> int:
        """Persist current vote-ranked attempts for queries that already have predictions.

        AIRV only writes a complete submission at the end of ``result()``. A
        deadline kill would otherwise discard every finished view. This snapshot
        is single-process and skips puzzles with no votes yet.
        """
        if not save_path:
            return 0
        local_bundle = (
            self._local_hmap,
            self._local_preds,
            getattr(self, "_local_trajectories", {}),
            getattr(self, "_local_view_records", {}),
            getattr(self, "_local_view_products", {}),
        )
        submission: Dict[str, List[Dict[str, Any]]] = {}
        written_queries = 0
        for name, puzzle in self.test_puzzles.items():
            rows: List[Dict[str, Any]] = []
            predicted_any = False
            for pair in puzzle["test"]:
                input_hash = grid_hash(arc_grid_to_np(pair["input"]))
                p_map: Dict[Any, List[float]] = {}
                for stored_pred in self._prediction_stats_for_input(
                    self._local_preds, name, input_hash
                ):
                    if isinstance(stored_pred, tuple) and len(stored_pred) == 2 and isinstance(stored_pred[1], list):
                        pred_hash, stats = stored_pred
                        aggregate = p_map.setdefault(pred_hash, [0.0 for _ in range(len(stats))])
                        if len(aggregate) < len(stats):
                            aggregate.extend(0.0 for _ in range(len(stats) - len(aggregate)))
                        for stat_index, value in enumerate(stats):
                            aggregate[stat_index] += value
                    else:
                        pred_hash, score = stored_pred
                        p_map.setdefault(pred_hash, [0, 0.0, 0.0, 0])
                        p_map[pred_hash][0] += 1
                        p_map[pred_hash][1] += score
                if not p_map:
                    rows.append({})
                    continue
                for _hash, stats in p_map.items():
                    if stats[0]:
                        stats[1] /= stats[0]
                ranked = ARC._rank_prediction_candidates(list(p_map.items()), "votes")
                pred_grids = []
                for pred_hash, _stats in ranked[: self.submission_K]:
                    if pred_hash in local_bundle[0]:
                        pred_grids.append(local_bundle[0][pred_hash])
                if not pred_grids:
                    rows.append({})
                    continue
                while len(pred_grids) < self.submission_K:
                    pred_grids.append(pred_grids[0])
                rows.append(
                    {
                        f"attempt_{index + 1}": np.asarray(grid).tolist()
                        for index, grid in enumerate(pred_grids)
                    }
                )
                predicted_any = True
                written_queries += 1
            if predicted_any:
                submission[name] = rows
        if not submission:
            return 0
        os.makedirs(save_path, exist_ok=True)
        destination = os.path.join(save_path, "submission.json")
        temporary = destination + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(submission, handle)
        os.replace(temporary, destination)
        return written_queries

    def result(
        self,
        save_path: Optional[str],
        rank: int,
        world_size: int,
        group: Optional[torch.distributed.ProcessGroup] = None,
        trajectory_mode: str = "selected",
    ) -> Optional[Dict[str, float]]:
        # Gather predictions to rank 0 for voting
        if world_size > 1:
            global_hmap_preds = [None for _ in range(world_size)] if rank == 0 else None
            dist.gather_object(
                (
                    self._local_hmap,
                    self._local_preds,
                    self._local_trajectories,
                    self._local_view_records,
                    self._local_view_products,
                ),
                global_hmap_preds,
                dst=0,
                group=group,
            )
        else:
            global_hmap_preds = [
                (
                    self._local_hmap,
                    self._local_preds,
                    self._local_trajectories,
                    self._local_view_records,
                    self._local_view_products,
                )
            ]

        # Rank 0 logic
        if rank != 0:
            return

        submission = {}
        correct = [0.0 for _ in range(len(self.pass_Ks))]
        group_correct = {
            group_name: [0.0 for _ in range(len(self.pass_Ks))]
            for group_name in self.task_group_prefixes
        }
        group_task_counts = {group_name: 0 for group_name in self.task_group_prefixes}
        selected_trajectories = []
        debug_trajectories = []
        candidate_diagnostics = []
        derived_hmap: Dict[Any, np.ndarray] = {}

        for name, puzzle in self.test_puzzles.items():
            task_group = self._task_group(name)
            if task_group is not None:
                group_task_counts[task_group] += 1
            # Process test examples in this puzzle
            submission[name] = []
            num_test_correct = [0 for _ in range(len(self.pass_Ks))]
            for query_index, pair in enumerate(puzzle["test"]):
                input_hash = grid_hash(arc_grid_to_np(pair["input"]))
                label_hash = (
                    grid_hash(arc_grid_to_np(pair["output"]))
                    if self.query_labels_available
                    else None
                )

                p_map = {}
                trajectory_entries = []
                for hmap, preds, local_trajectories, _view_records, *_extra in global_hmap_preds:  # type: ignore
                    for stored_pred in self._prediction_stats_for_input(preds, name, input_hash):
                        if isinstance(stored_pred, tuple) and len(stored_pred) == 2 and isinstance(stored_pred[1], list):
                            h, stats = stored_pred
                            aggregate = p_map.setdefault(
                                h, [0.0 for _ in range(len(stats))]
                            )
                            if len(aggregate) < len(stats):
                                aggregate.extend(
                                    0.0 for _ in range(len(stats) - len(aggregate))
                                )
                            if len(aggregate) != len(stats):
                                raise ValueError(
                                    "inconsistent structure-critic member counts across ranks"
                                )
                            for stat_index, value in enumerate(stats):
                                aggregate[stat_index] += value
                        else:
                            h, q = stored_pred
                            p_map.setdefault(h, [0, 0.0, 0.0, 0])
                            p_map[h][0] += 1
                            p_map[h][1] += q
                    trajectory_entries.extend(self._trajectory_entries_for_input(local_trajectories, name, input_hash))

                if not len(p_map):
                    print (f"Puzzle {name} has no predictions.")
                    continue

                for h, stats in p_map.items():
                    stats[1] /= stats[0]
                candidate_items = list(p_map.items())
                if self.candidate_ranking == "structure_critic_ensemble":
                    self._finalize_structure_ensemble_stats(candidate_items)
                else:
                    for _h, stats in candidate_items:
                        stats[2] = (
                            stats[2] / stats[3]
                            if stats[3] > 0
                            else float("-inf")
                        )

                if self.candidate_ranking == "view_product":
                    product_candidates, product_grids = (
                        self._view_product_candidates_for_input(
                            global_hmap_preds,
                            name,
                            input_hash,
                        )
                    )
                    derived_hmap.update(product_grids)
                    baseline_candidates = self._rank_prediction_candidates(
                        candidate_items,
                        "votes",
                    )
                    product_hashes = {
                        candidate_hash
                        for candidate_hash, _stats in product_candidates
                    }
                    p_map = product_candidates + [
                        item
                        for item in baseline_candidates
                        if item[0] not in product_hashes
                    ]
                    candidate_sources = {
                        candidate_hash: "view_product"
                        for candidate_hash in product_hashes
                    }
                else:
                    p_map = self._rank_prediction_candidates(
                        candidate_items,
                        self.candidate_ranking,
                    )
                    candidate_sources = None
                if self.candidate_ranking == "mean_score_diverse":
                    candidate_grids = {
                        candidate_hash: hmap[candidate_hash]
                        for hmap, _preds, _trajectories, _view_records, *_extra in global_hmap_preds
                        for candidate_hash, _stats in p_map
                        if candidate_hash in hmap
                    }
                    p_map = self._promote_diverse_second(
                        p_map,
                        candidate_grids,
                        self.candidate_diversity_weight,
                    )
                selected_hash, selected_stats = p_map[0]
                selected_correct = (
                    selected_hash == label_hash
                    if label_hash is not None
                    else None
                )
                diagnostic_limit = (
                    len(p_map)
                    if self.include_intermediate_candidates
                    or self.save_view_diagnostics
                    or self.candidate_ranking
                    in {"structure_critic", "structure_critic_ensemble"}
                    else max(
                        self.submission_K,
                        max(self.pass_Ks, default=self.submission_K),
                    )
                )
                candidate_diagnostics.append(
                    self._candidate_diagnostic(
                        name=name,
                        task_group=task_group,
                        query_index=query_index,
                        input_hash=input_hash,
                        ranked_candidates=p_map,
                        label_hash=label_hash,
                        limit=diagnostic_limit,
                        include_source_stats=self.include_intermediate_candidates,
                        candidate_sources=candidate_sources,
                    )
                )

                if trajectory_mode in {"selected", "debug"}:
                    selected_entry = self._choose_representative_trajectory_entry(trajectory_entries, selected_hash)
                    selected_trajectory = self._load_trajectory_entry(selected_entry)
                    if selected_trajectory is not None:
                        payload = dict(selected_trajectory)
                        payload["task_name"] = name
                        payload["input_hash"] = input_hash
                        payload["selected_pred_hash"] = selected_hash
                        payload["selected_vote_count"] = selected_stats[0]
                        payload["selected_mean_score"] = selected_stats[1]
                        payload["selected_is_correct"] = selected_correct
                        selected_trajectories.append(payload)
                if trajectory_mode == "debug" and selected_correct is False:
                    debug_entry = self._choose_debug_trajectory_entry(trajectory_entries)
                    debug_trajectory = self._load_trajectory_entry(debug_entry)
                    if debug_trajectory is not None:
                        payload = dict(debug_trajectory)
                        payload["task_name"] = name
                        payload["input_hash"] = input_hash
                        payload["selected_pred_hash"] = selected_hash
                        payload["selected_vote_count"] = selected_stats[0]
                        payload["selected_mean_score"] = selected_stats[1]
                        payload["selected_is_correct"] = selected_correct
                        payload["label_hash"] = label_hash
                        debug_trajectories.append(payload)

                # vote for different Ks
                if label_hash is not None:
                    for i, k in enumerate(self.pass_Ks):
                        ok = False
                        for h, stats in p_map[:k]:
                            ok |= h == label_hash

                        num_test_correct[i] += ok

                # Query grids
                pred_grids = []
                for h, stats in p_map[:self.submission_K]:
                    if h in derived_hmap:
                        pred_grids.append(derived_hmap[h])
                        continue
                    for hmap, preds, local_trajectories, _view_records, *_extra in global_hmap_preds:  # type: ignore
                        if h in hmap:
                            pred_grids.append(hmap[h])
                            break

                # Pad to K
                while len(pred_grids) < self.submission_K:
                    pred_grids.append(pred_grids[0])

                submission[name].append({f"attempt_{i + 1}": grid.tolist() for i, grid in enumerate(pred_grids)})

            # Total correctness
            if self.query_labels_available:
                for i in range(len(self.pass_Ks)):
                    task_score = num_test_correct[i] / len(puzzle["test"])
                    correct[i] += task_score
                    if task_group is not None:
                        group_correct[task_group][i] += task_score

        # Save submission
        if save_path is not None:
            with open(os.path.join(save_path, "submission.json"), "w") as f:
                json.dump(submission, f)
            with open(
                os.path.join(save_path, "candidate_diagnostics.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    {
                        "format_version": 2,
                        "pass_Ks": list(self.pass_Ks),
                        "submission_K": self.submission_K,
                        "candidate_ranking": self.candidate_ranking,
                        "query_labels_available": self.query_labels_available,
                        "view_product_readout": {
                            "enabled": self.candidate_ranking == "view_product",
                            "shape_conditioned": True,
                            "color_combination": "sum_log_softmax_equivalent_geometric_product",
                            "ordering": "product_candidates_first_then_vote_ranked_independent_fallback",
                            "uses_query_labels": False,
                            "additional_model_forwards": 0,
                        },
                        "queries": candidate_diagnostics,
                    },
                    handle,
                )
            if self.save_view_diagnostics:
                with open(
                    os.path.join(save_path, "view_diagnostics.json"),
                    "w",
                    encoding="utf-8",
                ) as handle:
                    json.dump(
                        self._view_diagnostics_payload(global_hmap_preds),
                        handle,
                    )
            if trajectory_mode in {"selected", "debug"} and len(selected_trajectories):
                self._save_curated_trajectories(
                    save_path,
                    "selected.json",
                    {
                        "save_mode": "selected",
                        "trajectories": selected_trajectories,
                    },
                )
            if trajectory_mode == "debug" and len(debug_trajectories):
                self._save_curated_trajectories(
                    save_path,
                    "debug.json",
                    {
                        "save_mode": "debug",
                        "trajectories": debug_trajectories,
                    },
                )
        if self._trajectory_spool_dir is not None:
            shutil.rmtree(self._trajectory_spool_dir, ignore_errors=True)

        # Final result
        if not self.query_labels_available:
            return {}
        all_results = {f"ARC/pass@{k}": correct[i] / len(self.test_puzzles) for i, k in enumerate(self.pass_Ks)}
        for group_name, task_count in group_task_counts.items():
            if task_count == 0:
                continue
            for i, k in enumerate(self.pass_Ks):
                all_results[f"ARC/{group_name}/pass@{k}"] = (
                    group_correct[group_name][i] / task_count
                )

        return all_results
