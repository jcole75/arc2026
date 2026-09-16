#!/usr/bin/env python3
"""Molt ChatAgent adapter for the label-safe OpenCode ARC training episode.

Molt supplies a session-scoped OpenAI endpoint that captures the actual token
IDs and behavior log probabilities.  This adapter gives that endpoint to the
existing isolated OpenCode harness, then grades the final source only against
training pairs.  It is an adapter contract, not a training launcher.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlparse

from scripts import eval_opencode_precommit_reconcile_arc2 as evaluator
from scripts.opencode_flashreinforce_reward import (
    episode_from_label,
    grade_training_episode,
)
from src.modules import opencode_arc_runner as harness


AGENT_SCHEMA = "opencode-flashreinforce-chat-agent-v1"


def _positive_seconds(name: str, default: float, maximum: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be numeric") from exc
    if not 0 < value <= maximum:
        raise RuntimeError(f"{name} must be positive and at most {maximum}")
    return value


def _session_root(ctx: Any) -> str:
    value = str(getattr(ctx, "session_url", ""))
    parsed = urlparse(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError("Molt session_url must be a loopback HTTP endpoint")
    if not parsed.path.startswith("/s/"):
        raise RuntimeError("Molt session_url is missing the session-scoped path")
    return value.rstrip("/")


def _run_episode_sync(ctx: Any) -> dict[str, Any]:
    episode = episode_from_label(ctx.label)
    session_root = _session_root(ctx)
    opencode_bin = os.environ.get("FLASHREINFORCE_OPENCODE_BIN", "/usr/local/bin/opencode")
    bwrap_bin = os.environ.get("FLASHREINFORCE_BWRAP_BIN", "/usr/bin/bwrap")
    timeout_seconds = _positive_seconds("FLASHREINFORCE_AGENT_TIMEOUT_SECONDS", 900.0, 3600.0)
    reward_timeout = _positive_seconds("FLASHREINFORCE_REWARD_TIMEOUT_SECONDS", 15.0, 120.0)
    scratch_parent = Path(os.environ.get("FLASHREINFORCE_SCRATCH_ROOT", "/tmp"))
    if not scratch_parent.is_dir():
        raise RuntimeError("FLASHREINFORCE_SCRATCH_ROOT must be an existing directory")
    with tempfile.TemporaryDirectory(prefix="molt-opencode-arc-", dir=scratch_parent) as temporary:
        scratch = Path(temporary)
        # This writes visible training labels plus the withheld training input.
        # The held-out output remains only in episode._host_reward_payload.
        harness.seed_task_code_workspace(
            episode.model_task,
            scratch,
            base_url=session_root,
            model_id=str(ctx.model_name),
            include_test_inputs=True,
        )
        model_result, _text, _events = harness.run_opencode_agent(
            scratch,
            base_url=session_root,
            model=f"llama.cpp/{ctx.model_name}",
            timeout_s=timeout_seconds,
            opencode_bin=opencode_bin,
            sandbox=True,
            bwrap_bin=bwrap_bin,
            prompt=evaluator.CODE_ONLY_PROMPT,
            variant=os.environ.get("FLASHREINFORCE_OPENCODE_VARIANT", "xhigh"),
            stop_path=scratch / "solver_done.json",
            stop_watch_path=scratch / "solver.py",
            sandbox_network_mode="isolated",
        )
        source_path = scratch / "solver.py"
        if not source_path.is_file():
            raise RuntimeError("OpenCode returned without a solver.py artifact")
        source = source_path.read_bytes()
        source_sha256 = hashlib.sha256(source).hexdigest()
        reward = grade_training_episode(
            source,
            source_sha256=source_sha256,
            episode=episode,
            scratch_parent=scratch,
            timeout_seconds=reward_timeout,
            bwrap_bin=bwrap_bin,
        )
        if reward["status"] != "scored":
            # Molt drops runner exceptions.  Do not convert verifier downtime or
            # a timeout into an incorrect-program reward.
            raise RuntimeError(f"ARC reward unavailable: {reward['status']}")
        usage = model_result.get("usage") if isinstance(model_result, dict) else {}
        return {
            "schema": AGENT_SCHEMA,
            "reward": float(reward["reward"]),
            "heldout_exact": float(bool(reward["heldout_exact"])),
            "visible_exact_fraction": float(reward["visible_exact_fraction"]),
            "compile_ok": float(bool(reward["compile_ok"])),
            "reward_seconds": float(reward["seconds"]),
            "agent_timed_out": float(bool(model_result.get("timed_out"))) if isinstance(model_result, dict) else 0.0,
            "agent_steps": float(usage.get("steps") or 0) if isinstance(usage, dict) else 0.0,
            "source_sha256": source_sha256,
            "episode_sha256": episode.episode_sha256,
        }


async def run_episode(ctx: Any) -> dict[str, Any]:
    """Run blocking OpenCode and sandbox work away from Molt's event loop."""
    return await asyncio.to_thread(_run_episode_sync, ctx)


try:
    import torch
    from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result
except ModuleNotFoundError:  # local contract tests need not install the CUDA stack
    ChatAgent = ChatAgentRunner = ChatContext = Result = None


if ChatAgent is not None:
    class ArcOpenCodeAgent(ChatAgent):
        async def run(self, ctx: ChatContext) -> Result:
            outcome = await run_episode(ctx)
            reward = torch.tensor(outcome["reward"], dtype=torch.float32)
            scalar_info = {
                key: value
                for key, value in outcome.items()
                if key in {
                    "heldout_exact", "visible_exact_fraction", "compile_ok",
                    "reward_seconds", "agent_timed_out", "agent_steps",
                }
            }
            return Result(reward=reward, score=reward, info=scalar_info)


    class AgentRunner(ChatAgentRunner):
        def __init__(self):
            super().__init__(ArcOpenCodeAgent)
else:
    class AgentRunner:  # pragma: no cover - gives a clear error outside Molt
        def __init__(self):
            raise RuntimeError("Molt is required to instantiate AgentRunner")
