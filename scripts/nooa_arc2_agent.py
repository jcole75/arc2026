#!/usr/bin/env python3
"""Guest-side NOOA agent for the label-safe whole-task ARC-2 adapter.

This file is executed only inside the outer bubblewrap network/filesystem
sandbox built by ``eval_nooa_arc2.py``.  It deliberately has no scoring code
and never opens a solutions file.
"""

from __future__ import annotations

from nooa import Agent, hidden, strategy
from pydantic import BaseModel, Field


with hidden:
    import argparse
    import asyncio
    import json
    import os
    from pathlib import Path
    import subprocess
    from typing import Any

    from nooa.config import CodeActConfig, PredictConfig
    from nooa.strategies import CodeActStrategy, PredictStrategy
    from nooa.unifiedllm import CompletionClient


RESULT_PREFIX = "NOOA_ARC_RESULT="
_ALLOWED_READS = frozenset({"README.md", "arc_data.json", "solver.py", "tests.py"})


class CandidateSet(BaseModel):
    test_outputs: list[list[list[int]]]


class DirectCandidates(BaseModel):
    candidate_sets: list[CandidateSet] = Field(min_length=2, max_length=2)
    summary: str = ""


class SolverStatus(BaseModel):
    training_verified: bool
    summary: str = ""


def _workspace() -> Path:
    value = Path(os.environ.get("NOOA_ARC_WORKSPACE", "/workspace")).resolve()
    if value != Path("/workspace"):
        raise RuntimeError(f"unexpected guest workspace: {value}")
    return value


def _llm() -> CompletionClient:
    model_id = os.environ["NOOA_ARC_MODEL_ID"]
    return CompletionClient(
        model=f"openai/{model_id}",
        api_base=os.environ["NOOA_ARC_BASE_URL"],
        api_key="local",
        temperature=0.0,
        max_tokens=int(os.environ.get("NOOA_ARC_OUTPUT_TOKENS", "16384")),
    )


async def run_direct() -> dict[str, Any]:
    task = json.loads((_workspace() / "task_projection.json").read_text(encoding="utf-8"))
    llm = _llm()

    class DirectArcAgent(Agent, llm=llm):
        @strategy(
            PredictStrategy(
                config=PredictConfig(
                    max_tokens=int(os.environ.get("NOOA_ARC_OUTPUT_TOKENS", "16384")),
                    temperature=0.0,
                    max_retries=3,
                )
            )
        )
        async def solve(self, task_projection: dict[str, Any]) -> DirectCandidates:
            """Solve one ARC task directly with no tools or code execution.

            Infer one rule shared by every test input. Return exactly two coherent
            candidate sets in test-input order: the best rule first and a genuinely
            different second-best rule second. Each output must be a rectangular
            grid of integer colors 0-9. Do not invent arbitrary one-cell changes.
            """

            ...

    result = await DirectArcAgent().solve(task)
    return {"stage": "direct", "result": result.model_dump(), "tool_trace": []}


async def run_code() -> dict[str, Any]:
    llm = _llm()
    workspace = _workspace()

    class CodeArcAgent(Agent, llm=llm):
        def __init__(self) -> None:
            super().__init__()
            self._workspace = workspace
            self._tool_trace: list[dict[str, Any]] = []

        def read_workspace_file(self, name: str) -> str:
            """Read README.md, arc_data.json, solver.py, or tests.py."""

            if name not in _ALLOWED_READS:
                raise ValueError(f"file is not agent-readable: {name}")
            text = (self._workspace / name).read_text(encoding="utf-8")
            self._tool_trace.append({"name": "read_workspace_file", "arguments": {"name": name}})
            return text

        def write_solver(self, source: str) -> str:
            """Replace solver.py with source defining transform(grid)."""

            if "def transform" not in source:
                raise ValueError("solver source must define transform(grid)")
            (self._workspace / "solver.py").write_text(source, encoding="utf-8")
            self._tool_trace.append(
                {
                    "name": "write_solver",
                    "arguments": {"bytes": len(source.encode("utf-8"))},
                }
            )
            return "solver.py updated"

        def run_training_tests(self) -> str:
            """Run the immutable training-pair verifier; it never runs test inputs."""

            completed = subprocess.run(
                ["/usr/bin/python3", "tests.py"],
                cwd=self._workspace,
                capture_output=True,
                text=True,
                timeout=90,
                env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            )
            output = (completed.stdout + "\n" + completed.stderr).strip()[-12000:]
            self._tool_trace.append(
                {
                    "name": "run_training_tests",
                    "arguments": {},
                    "status": "passed" if completed.returncode == 0 else "failed",
                    "output": output,
                }
            )
            return f"returncode={completed.returncode}\n{output}"

        @strategy(
            CodeActStrategy(
                config=CodeActConfig(
                    max_iterations=int(os.environ.get("NOOA_ARC_MAX_ITERATIONS", "10")),
                    max_retries=3,
                    max_tokens=int(os.environ.get("NOOA_ARC_OUTPUT_TOKENS", "16384")),
                    temperature=0.0,
                    cell_timeout=90.0,
                    max_tool_calls=int(os.environ.get("NOOA_ARC_MAX_TOOL_CALLS", "40")),
                )
            )
        )
        async def implement_shared_solver(self) -> SolverStatus:
            """Implement one executable ARC transformation for the whole task.

            Read the supplied label-free workspace, infer one rule shared by every
            test input, write ``def transform(grid)`` to solver.py, and iterate using
            only run_training_tests(). The verifier checks training pairs only and
            never reveals or executes test outputs. Do not run transform on a test
            input, print test predictions, inspect paths outside the workspace, or
            use any network service. Return training_verified=true only after the
            immutable verifier reports success.
            """

            ...

    agent = CodeArcAgent()
    try:
        result = await agent.implement_shared_solver()
        result_payload: dict[str, Any] = result.model_dump()
    except Exception as exc:  # Keep a machine-readable artifact for bounded smoke runs.
        result_payload = {
            "training_verified": False,
            "summary": f"{type(exc).__name__}: {exc}",
        }
    return {
        "stage": "code",
        "result": result_payload,
        "tool_trace": agent._tool_trace,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("direct", "code"), required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = asyncio.run(run_direct() if args.stage == "direct" else run_code())
    print(RESULT_PREFIX + json.dumps(payload, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
