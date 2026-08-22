#!/usr/bin/env python3
"""Nested whole-task screen of compact DRM path-critic latent pools.

Pool selection uses an inner validation task set.  The selected pool is then
gated exactly once on a disjoint outer task set, with mean-over-path sibling
selection fixed before training.  The DRM stays frozen and query labels are
never loaded.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import wandb

from models.drm_rl import PathStateCritic
from pretrain import create_dataloader, init_train_state
from scripts.analyze_path_critic_decision_time import score_decision_modes
from scripts.train_drm_path_critic_calibration import (
    _collect,
    _critic_update,
    _exact_critic_update,
    _filter_rows,
    _load_config,
    _pearson,
    _sha256,
    _task_identifiers,
    deterministic_task_split,
    score_calibration_metrics,
)
from train_drm_rl import _batch_stream


POOL_NAMES = ("mean", "uncertainty", "unresolved", "instability", "confidence")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--load-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--prompt-batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--augmentation-views", type=int, default=2)
    parser.add_argument("--gradient-boundaries", type=int, default=4)
    parser.add_argument("--inner-prompts", type=int, default=64)
    parser.add_argument("--outer-prompts", type=int, default=64)
    parser.add_argument("--outer-fraction", type=float, default=0.20)
    parser.add_argument("--inner-fraction", type=float, default=0.20)
    parser.add_argument("--critic-hidden-size", type=int, default=256)
    parser.add_argument("--critic-learning-rate", type=float, default=3e-4)
    parser.add_argument("--critic-epochs", type=int, default=1)
    parser.add_argument("--critic-polyak", type=float, default=0.995)
    parser.add_argument("--token-temperature", type=float, default=0.9)
    parser.add_argument("--position-temperature", type=float, default=0.5)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=820181)
    parser.add_argument("--wandb-project", default="ARC-2026-DRM-RL")
    parser.add_argument("--run-name", default="drm_path_critic_pool_screen")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    parser.add_argument("--expected-checkpoint-sha256")
    return parser.parse_args()


def _fixed_pool_buffer(
    model: torch.nn.Module,
    loader,
    identifiers: set[int],
    *,
    prompts: int,
    seed: int,
    args: argparse.Namespace,
    config,
    train_state,
) -> dict[str, object]:
    stream = _batch_stream(loader)
    view_rng = np.random.Generator(np.random.Philox(seed + 1_000_003))
    rollout_generator = torch.Generator(device="cuda")
    rollout_generator.manual_seed(seed + 2_000_003)
    pools: dict[str, list[torch.Tensor]] = {name: [] for name in POOL_NAMES}
    rewards: list[torch.Tensor] = []
    exact: list[torch.Tensor] = []
    puzzle_ids: list[torch.Tensor] = []
    collected = 0
    attempts = 0
    while collected < prompts:
        attempts += 1
        if attempts > 20_000:
            raise RuntimeError("could not collect enough fixed critic prompts")
        _set_name, batch, _effective = next(stream)
        selected = _filter_rows(batch, identifiers, prompts - collected)
        if selected is None:
            continue
        count = int(selected["inputs"].shape[0])
        mean, reward, label, row_ids, bank = _collect(
            model,
            selected,
            args=args,
            view_rng=view_rng,
            rollout_generator=rollout_generator,
            stage_step=0,
            config=config,
            train_state=train_state,
            record_feature_pool_bank=True,
        )
        if bank is None or set(bank) != set(POOL_NAMES):
            raise RuntimeError("unexpected critic feature pool schema")
        for name in POOL_NAMES:
            pools[name].append(bank[name])
        torch.testing.assert_close(bank["mean"], mean)
        rewards.append(reward)
        exact.append(label)
        puzzle_ids.append(row_ids)
        collected += count
    payload: dict[str, object] = {
        "feature_pool_bank": {
            name: torch.cat(rows, dim=1) for name, rows in pools.items()
        },
        "rewards": torch.cat(rewards),
        "exact": torch.cat(exact),
        "puzzle_identifiers": torch.cat(puzzle_ids),
        "canonical_prompts": collected,
    }
    observed = set(int(value) for value in payload["puzzle_identifiers"].tolist())
    if not observed <= identifiers:
        raise RuntimeError("fixed critic buffer crossed its whole-task split")
    return payload


def _evaluate(
    exact_heads: dict[str, PathStateCritic],
    reward_head: PathStateCritic,
    buffer: dict[str, object],
    *,
    hidden_size: int,
    group_size: int,
) -> dict[str, object]:
    bank = buffer["feature_pool_bank"]
    assert isinstance(bank, dict)
    rewards = buffer["rewards"]
    exact = buffer["exact"]
    assert isinstance(rewards, torch.Tensor) and isinstance(exact, torch.Tensor)
    device = next(reward_head.parameters()).device

    def report(scores: torch.Tensor) -> dict[str, object]:
        cpu = scores.detach().to("cpu")
        return {
            "state": score_calibration_metrics(
                cpu, rewards, exact, group_size=group_size
            ),
            "decision": score_decision_modes(
                cpu, exact, group_size=group_size
            ),
        }

    exact_reports: dict[str, object] = {}
    with torch.no_grad():
        for name, head in exact_heads.items():
            head.eval()
            exact_reports[name] = report(head(bank[name].to(device)))
        reward_head.eval()
        reward_scores = reward_head(bank["mean"].to(device))

    mean_features = bank["mean"].to(torch.float32)
    baseline_scores = {
        "confidence_mean": mean_features[..., hidden_size + 2],
        "negative_entropy_mean": -mean_features[..., hidden_size + 4],
        "stability": mean_features[..., hidden_size + 6],
        "agreement": mean_features[..., hidden_size + 7],
    }
    comparators = {"reward_critic": report(reward_scores)}
    comparators.update({name: report(scores) for name, scores in baseline_scores.items()})
    return {"exact_heads": exact_reports, "comparators": comparators}


def _metric(report: dict[str, object], path: tuple[str, ...]) -> float:
    value: object = report
    for key in path:
        assert isinstance(value, dict)
        value = value[key]
    return float(value) if value is not None else -1.0


def _select_pool(inner: dict[str, object]) -> str:
    heads = inner["exact_heads"]
    assert isinstance(heads, dict)
    return max(
        POOL_NAMES,
        key=lambda name: (
            _metric(heads[name], ("decision", "mean_path", "exact_top1_recall")),
            _metric(heads[name], ("state", "exact_auc")),
            _metric(
                heads[name],
                ("decision", "terminal_boundary", "exact_top1_recall"),
            ),
            -POOL_NAMES.index(name),
        ),
    )


def _outer_gate(
    selected_pool: str,
    outer: dict[str, object],
) -> dict[str, object]:
    heads = outer["exact_heads"]
    comparators = outer["comparators"]
    assert isinstance(heads, dict) and isinstance(comparators, dict)
    selected = heads[selected_pool]
    selected_auc = _metric(selected, ("state", "exact_auc"))
    selected_recall = _metric(
        selected, ("decision", "mean_path", "exact_top1_recall")
    )
    baseline_auc = max(
        _metric(value, ("state", "exact_auc")) for value in comparators.values()
    )
    baseline_recall = max(
        _metric(value, ("decision", "mean_path", "exact_top1_recall"))
        for value in comparators.values()
    )
    reward_pearson = _metric(
        comparators["reward_critic"], ("state", "reward_pearson")
    )
    label_free_pearson = max(
        _metric(value, ("state", "reward_pearson"))
        for name, value in comparators.items()
        if name != "reward_critic"
    )
    state = selected["state"]
    assert isinstance(state, dict)
    enough = (
        int(state["exact_positive_trajectories"]) >= 2
        and int(state["exact_negative_trajectories"]) >= 2
    )
    passed = bool(
        enough
        and selected_auc >= baseline_auc + 0.02
        and selected_recall >= baseline_recall + 0.05
        and reward_pearson > label_free_pearson
    )
    return {
        "passed": passed,
        "selected_pool": selected_pool,
        "decision_mode": "mean_path",
        "selected_state_auc": selected_auc,
        "best_comparator_state_auc": baseline_auc,
        "selected_mean_path_recall": selected_recall,
        "best_comparator_mean_path_recall": baseline_recall,
        "reward_critic_pearson": reward_pearson,
        "best_label_free_reward_pearson": label_free_pearson,
        "enough_exact_support": enough,
        "criterion": (
            "inner-selected pool on disjoint outer tasks; state AUC +0.02; "
            "mean-path conditional top-one recall +0.05; shaped-reward critic "
            "Pearson above every label-free baseline"
        ),
    }


def main() -> None:
    args = _parse_args()
    counts = (
        args.steps,
        args.prompt_batch_size,
        args.group_size,
        args.augmentation_views,
        args.gradient_boundaries,
        args.inner_prompts,
        args.outer_prompts,
        args.critic_hidden_size,
        args.critic_epochs,
        args.checkpoint_interval,
    )
    if min(counts) <= 0 or args.group_size <= 1:
        raise ValueError("critic pool-screen counts must be positive and grouped")
    if not 0 <= args.critic_polyak < 1:
        raise ValueError("critic Polyak coefficient must be in [0,1)")
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_sha = _sha256(args.load_checkpoint)
    if args.expected_checkpoint_sha256 and checkpoint_sha != args.expected_checkpoint_sha256:
        raise ValueError("source checkpoint SHA-256 does not match expectation")
    task_ids = _task_identifiers(args.data_path)
    inner_candidate, outer_ids = deterministic_task_split(
        task_ids, holdout_fraction=args.outer_fraction, seed=args.seed
    )
    train_ids, inner_ids = deterministic_task_split(
        inner_candidate,
        holdout_fraction=args.inner_fraction,
        seed=args.seed + 1_000_003,
    )
    split = {
        "training_task_identifiers": train_ids,
        "inner_selection_task_identifiers": inner_ids,
        "outer_confirmation_task_identifiers": outer_ids,
        "holdout_unit": "whole puzzle identifier/task",
        "query_labels_loaded": False,
    }
    (args.output_dir / "nested_task_split.json").write_text(
        json.dumps(split, indent=2, sort_keys=True) + "\n"
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config = _load_config(args)
    loader, metadata = create_dataloader(
        config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    calibration_config = config.model_copy(deep=True)
    calibration_config.seed = args.seed + 10_000_003
    calibration_loader, _ = create_dataloader(
        calibration_config,
        "train",
        rank=0,
        world_size=1,
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=args.prompt_batch_size,
    )
    train_state = init_train_state(config, metadata, rank=0, world_size=1)
    train_state.model.requires_grad_(False).eval()
    hidden_size = int(config.arch.hidden_size)
    input_dim = hidden_size + 9

    inner_buffer = _fixed_pool_buffer(
        train_state.model,
        calibration_loader,
        set(inner_ids),
        prompts=args.inner_prompts,
        seed=args.seed + 20_000_003,
        args=args,
        config=config,
        train_state=train_state,
    )
    outer_buffer = _fixed_pool_buffer(
        train_state.model,
        calibration_loader,
        set(outer_ids),
        prompts=args.outer_prompts,
        seed=args.seed + 30_000_003,
        args=args,
        config=config,
        train_state=train_state,
    )
    torch.save(inner_buffer, args.output_dir / "inner_support_buffer.pt")
    torch.save(outer_buffer, args.output_dir / "outer_support_buffer.pt")

    reward_head = PathStateCritic(input_dim, args.critic_hidden_size).to("cuda")
    reward_target = copy.deepcopy(reward_head).requires_grad_(False)
    reward_optimizer = torch.optim.AdamW(
        reward_head.parameters(), lr=args.critic_learning_rate, weight_decay=1e-4
    )
    exact_heads = {
        name: PathStateCritic(input_dim, args.critic_hidden_size).to("cuda")
        for name in POOL_NAMES
    }
    exact_targets = {
        name: copy.deepcopy(head).requires_grad_(False)
        for name, head in exact_heads.items()
    }
    exact_optimizers = {
        name: torch.optim.AdamW(
            head.parameters(), lr=args.critic_learning_rate, weight_decay=1e-4
        )
        for name, head in exact_heads.items()
    }
    protocol = {
        "algorithm": "nested whole-task compact path-critic pool screen",
        "source_checkpoint": str(args.load_checkpoint.resolve()),
        "source_checkpoint_sha256": checkpoint_sha,
        "source_config": str(args.source_config.resolve()),
        "data_path": str(args.data_path.resolve()),
        "task_split": split,
        "feature_pools": list(POOL_NAMES),
        "pool_selection": (
            "terminal-update inner mean-path recall, then state AUC, then "
            "terminal recall, then fixed pool order"
        ),
        "outer_gate_decision_mode": "mean_path",
        "steps": args.steps,
        "prompt_batch_size": args.prompt_batch_size,
        "group_size": args.group_size,
        "augmentation_views": args.augmentation_views,
        "gradient_boundaries": args.gradient_boundaries,
        "inner_prompts": args.inner_prompts,
        "outer_prompts": args.outer_prompts,
        "critic_hidden_size": args.critic_hidden_size,
        "critic_learning_rate": args.critic_learning_rate,
        "critic_epochs": args.critic_epochs,
        "critic_polyak": args.critic_polyak,
        "drm_parameter_updates": 0,
        "query_labels_loaded": False,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )
    run = wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        config=protocol,
        settings=wandb.Settings(_disable_stats=True),
    )

    stream = _batch_stream(loader)
    view_rng = np.random.Generator(np.random.Philox(args.seed + 40_000_003))
    rollout_generator = torch.Generator(device="cuda")
    rollout_generator.manual_seed(args.seed + 50_000_003)
    train_set = set(train_ids)
    milestones: list[dict[str, object]] = []
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        while True:
            _set_name, batch, _effective = next(stream)
            selected = _filter_rows(batch, train_set)
            if selected is not None:
                break
        mean, rewards, exact, identifiers, bank = _collect(
            train_state.model,
            selected,
            args=args,
            view_rng=view_rng,
            rollout_generator=rollout_generator,
            stage_step=step,
            config=config,
            train_state=train_state,
            record_feature_pool_bank=True,
        )
        if bank is None or set(bank) != set(POOL_NAMES):
            raise RuntimeError("training feature pool bank is invalid")
        torch.testing.assert_close(bank["mean"], mean)
        if not set(int(value) for value in identifiers.tolist()) <= train_set:
            raise RuntimeError("critic pool update contains a held-out task")
        metrics = _critic_update(
            reward_head,
            reward_target,
            reward_optimizer,
            mean,
            rewards,
            epochs=args.critic_epochs,
            polyak=args.critic_polyak,
        )
        for name in POOL_NAMES:
            update = _exact_critic_update(
                exact_heads[name],
                exact_targets[name],
                exact_optimizers[name],
                bank[name],
                exact,
                epochs=args.critic_epochs,
                polyak=args.critic_polyak,
            )
            metrics.update({f"{name}/{key}": value for key, value in update.items()})
        metrics["pool_screen/steps_per_second"] = step / max(
            time.monotonic() - started, 1e-9
        )

        if step % args.checkpoint_interval == 0 or step == args.steps:
            inner = _evaluate(
                exact_heads,
                reward_head,
                inner_buffer,
                hidden_size=hidden_size,
                group_size=args.group_size,
            )
            row = {"step": step, "inner": inner}
            milestones.append(row)
            (args.output_dir / f"inner_calibration_step_{step}.json").write_text(
                json.dumps(row, indent=2, sort_keys=True) + "\n"
            )
            for name in POOL_NAMES:
                report = inner["exact_heads"][name]
                metrics[f"inner/{name}/state_auc"] = _metric(
                    report, ("state", "exact_auc")
                )
                metrics[f"inner/{name}/mean_path_recall"] = _metric(
                    report, ("decision", "mean_path", "exact_top1_recall")
                )
        run.log(metrics, step=step)
        if step == 1 or step % 10 == 0:
            print(
                f"[critic-pool] step={step}/{args.steps} "
                f"reward_loss={metrics['critic/train_loss']:.5f} "
                f"steps_s={metrics['pool_screen/steps_per_second']:.3f}",
                flush=True,
            )

    terminal_inner = milestones[-1]["inner"]
    selected_pool = _select_pool(terminal_inner)
    outer = _evaluate(
        exact_heads,
        reward_head,
        outer_buffer,
        hidden_size=hidden_size,
        group_size=args.group_size,
    )
    gate = _outer_gate(selected_pool, outer)
    torch.save(
        {
            "step": args.steps,
            "input_dim": input_dim,
            "hidden_dim": args.critic_hidden_size,
            "reward_critic": reward_head.state_dict(),
            "exact_critics": {
                name: head.state_dict() for name, head in exact_heads.items()
            },
            "selected_pool": selected_pool,
            "task_split": split,
        },
        args.output_dir / f"critic_pool_step_{args.steps}.pt",
    )
    summary = {
        "protocol": protocol,
        "milestones": milestones,
        "selected_pool": selected_pool,
        "outer_confirmation": outer,
        "outer_gate": gate,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    marker = "POOL_GATE_PASSED" if gate["passed"] else "POOL_GATE_REJECTED"
    (args.output_dir / marker).touch()
    (args.output_dir / "PATH_CRITIC_POOL_SCREEN_COMPLETE").touch()
    run.finish()
    print(json.dumps({"selected_pool": selected_pool, "outer_gate": gate}, indent=2))


if __name__ == "__main__":
    main()
