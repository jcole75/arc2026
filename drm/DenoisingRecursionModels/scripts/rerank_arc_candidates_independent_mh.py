#!/usr/bin/env python3
"""Label-blind independent-MH reranking over an existing ARC candidate pool."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


FORBIDDEN_SCORE_FRAGMENTS = ("correct", "label", "target", "oracle")


def _weighted_choice(rng: random.Random, weights: list[float]) -> int:
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def _standardized_scores(
    scores: list[float], proposal: list[float], epsilon: float = 1e-12
) -> list[float]:
    mean = sum(p * score for p, score in zip(proposal, scores, strict=True))
    variance = sum(
        p * (score - mean) ** 2
        for p, score in zip(proposal, scores, strict=True)
    )
    if variance <= epsilon:
        return [0.0] * len(scores)
    scale = math.sqrt(variance)
    return [(score - mean) / scale for score in scores]


def rerank_query(
    query: dict[str, Any],
    *,
    score_field: str,
    beta: float,
    chains: int,
    burn_in: int,
    samples_per_chain: int,
    seed: int,
    top_k: int,
) -> dict[str, Any]:
    if any(fragment in score_field.lower() for fragment in FORBIDDEN_SCORE_FRAGMENTS):
        raise ValueError(f"score field is not label-blind: {score_field}")
    candidates = query.get("ranked_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("query has no ranked candidates")
    if chains <= 0 or burn_in < 0 or samples_per_chain <= 0 or top_k <= 0:
        raise ValueError("chain counts, samples, and top_k must be positive")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")

    votes = [float(candidate["vote_count"]) for candidate in candidates]
    scores = [float(candidate[score_field]) for candidate in candidates]
    if any(not math.isfinite(value) or value < 0 for value in votes):
        raise ValueError("vote counts must be finite and nonnegative")
    if any(not math.isfinite(value) for value in scores):
        raise ValueError("candidate scores must be finite")
    total_votes = sum(votes)
    if total_votes <= 0:
        raise ValueError("query has no positive proposal mass")
    proposal = [value / total_votes for value in votes]
    energy = _standardized_scores(scores, proposal)

    log_unnormalized = [math.log(p) + beta * e for p, e in zip(proposal, energy, strict=True)]
    shift = max(log_unnormalized)
    target_weights = [math.exp(value - shift) for value in log_unnormalized]
    target_total = sum(target_weights)
    target = [value / target_total for value in target_weights]

    rng = random.Random(seed)
    sample_counts = [0] * len(candidates)
    accepted = 0
    proposals = 0
    final_states: list[int] = []
    for _ in range(chains):
        state = _weighted_choice(rng, proposal)
        for iteration in range(burn_in + samples_per_chain):
            proposed = _weighted_choice(rng, proposal)
            log_acceptance = min(0.0, beta * (energy[proposed] - energy[state]))
            proposals += 1
            if math.log(max(rng.random(), 1e-300)) < log_acceptance:
                state = proposed
                accepted += 1
            if iteration >= burn_in:
                sample_counts[state] += 1
        final_states.append(state)

    total_samples = chains * samples_per_chain
    empirical = [count / total_samples for count in sample_counts]
    order = sorted(
        range(len(candidates)),
        key=lambda index: (
            -sample_counts[index],
            -target[index],
            -energy[index],
            int(candidates[index].get("rank", index + 1)),
        ),
    )
    exact_order = sorted(
        range(len(candidates)),
        key=lambda index: (
            -target[index],
            -energy[index],
            int(candidates[index].get("rank", index + 1)),
        ),
    )
    selected = []
    for mh_rank, index in enumerate(order[: min(top_k, len(order))], start=1):
        candidate = candidates[index]
        selected.append(
            {
                "mh_rank": mh_rank,
                "prediction_hash": candidate["prediction_hash"],
                "source_rank": int(candidate.get("rank", index + 1)),
                "vote_count": int(candidate["vote_count"]),
                "raw_score": scores[index],
                "standardized_energy": energy[index],
                "mh_sample_count": sample_counts[index],
                "mh_empirical_probability": empirical[index],
                "exact_tilted_probability": target[index],
            }
        )
    return {
        "task_name": query.get("task_name"),
        "task_group": query.get("task_group"),
        "query_index": query.get("query_index"),
        "candidate_count": len(candidates),
        "acceptance_rate": accepted / proposals,
        "sampled_unique_candidates": sum(count > 0 for count in sample_counts),
        "total_post_burn_samples": total_samples,
        "total_variation_to_exact_tilted_target": 0.5
        * sum(abs(a - b) for a, b in zip(empirical, target, strict=True)),
        "final_state_hashes": [candidates[index]["prediction_hash"] for index in final_states],
        "exact_tilted_top_k": [
            {
                "prediction_hash": candidates[index]["prediction_hash"],
                "source_rank": int(candidates[index].get("rank", index + 1)),
                "exact_tilted_probability": target[index],
            }
            for index in exact_order[: min(top_k, len(exact_order))]
        ],
        "selected": selected,
    }


def rerank_diagnostics(
    payload: dict[str, Any],
    *,
    score_field: str,
    beta: float,
    chains: int,
    burn_in: int,
    samples_per_chain: int,
    seed: int,
    top_k: int,
) -> dict[str, Any]:
    queries = payload.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("diagnostics contain no queries")
    rows = [
        rerank_query(
            query,
            score_field=score_field,
            beta=beta,
            chains=chains,
            burn_in=burn_in,
            samples_per_chain=samples_per_chain,
            seed=seed + index * 1_000_003,
            top_k=top_k,
        )
        for index, query in enumerate(queries)
    ]
    return {
        "schema_version": 1,
        "method": "independent_metropolis_hastings_over_empirical_drm_proposals",
        "label_blind": True,
        "score_field": score_field,
        "score_standardization": "proposal_weighted_per_query_z_score",
        "beta": beta,
        "chains": chains,
        "burn_in": burn_in,
        "samples_per_chain": samples_per_chain,
        "top_k": top_k,
        "seed": seed,
        "query_count": len(rows),
        "mean_acceptance_rate": sum(row["acceptance_rate"] for row in rows) / len(rows),
        "mean_total_variation_to_exact_tilted_target": sum(
            row["total_variation_to_exact_tilted_target"] for row in rows
        )
        / len(rows),
        "queries": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-field", default="mean_score")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--burn-in", type=int, default=16)
    parser.add_argument("--samples-per-chain", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()
    payload = json.loads(args.candidate_diagnostics.read_text(encoding="utf-8"))
    result = rerank_diagnostics(
        payload,
        score_field=args.score_field,
        beta=args.beta,
        chains=args.chains,
        burn_in=args.burn_in,
        samples_per_chain=args.samples_per_chain,
        seed=args.seed,
        top_k=args.top_k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "query_count", "mean_acceptance_rate", "mean_total_variation_to_exact_tilted_target"
    )}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
