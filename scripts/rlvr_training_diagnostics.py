"""Training admission and learning-signal accounting, including skipped groups."""
from __future__ import annotations


def group_diagnostics(group, metadata, disposition, result=None):
    episodes = group["episodes"]
    valid = [row for row in episodes if row.get("valid")]
    rewards = [row["reward"] for row in valid if "reward" in row]
    selection = ((result or {}).get("backend_audit") or {}).get("gradient_selection") or {}
    return {
        "task_id": group["identity"]["task_id"],
        "source": metadata.get("source", "unknown"),
        "size_quartile": metadata.get("size_quartile"),
        "visible_cells": metadata.get("visible_cells"),
        "disposition": disposition,
        "attempted_siblings": len(episodes), "valid_siblings": len(valid),
        "invalid_siblings": len(episodes) - len(valid),
        "source_written": sum(row.get("training_metrics", {}).get("source_written", False) for row in valid),
        "training_perfect": sum(row.get("training_metrics", {}).get("training_perfect", False) for row in valid),
        "query_exact_siblings": sum(row.get("query_exact_fraction") == 1.0 for row in valid),
        "reward_range": max(rewards) - min(rewards) if rewards else None,
        "rollout_tokens": sum(row.get("generated_tokens", 0) for row in valid),
        "selected_tokens": selection.get("selected_tokens", 0),
        "updated": disposition == "update_verified",
        "full_gradient_coverage": (result or {}).get("full_gradient_coverage"),
        "failures": [row.get("error", "unknown") for row in episodes if not row.get("valid")],
    }


def summarize_groups(rows):
    strata = {}
    for row in rows:
        key = f"{row['source']}/q{row['size_quartile']}"
        bucket = strata.setdefault(key, {"source": row["source"], "size_quartile": row["size_quartile"],
            "groups": 0, "updates": 0, "low_contrast_groups": 0, "no_solver_groups": 0,
            "invalid_groups": 0,
            "failed_updates": 0,
            "attempted_siblings": 0, "valid_siblings": 0, "invalid_siblings": 0,
            "source_written": 0, "training_perfect": 0, "query_exact_siblings": 0,
            "rollout_tokens": 0, "selected_tokens": 0})
        bucket["groups"] += 1
        bucket["updates"] += int(row["updated"])
        bucket["low_contrast_groups"] += int(row["disposition"] == "skip_low_dense_reward_contrast")
        bucket["no_solver_groups"] += int(row["disposition"] == "skip_no_solver_written")
        bucket["invalid_groups"] += int(row["disposition"] == "group_invalid")
        bucket["failed_updates"] += int(row["disposition"] == "update_failed")
        for name in ("attempted_siblings", "valid_siblings", "invalid_siblings", "source_written",
                     "training_perfect", "query_exact_siblings", "rollout_tokens", "selected_tokens"):
            bucket[name] += row[name]
    return {"groups": len(rows), "strata": list(strata.values()),
        "scope": "all admitted groups, including invalid, no-solver and low-contrast groups",
            "accuracy_scope": "valid training rollouts only; not held-out model accuracy"}
