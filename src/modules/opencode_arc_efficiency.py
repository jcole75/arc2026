"""ARC-specific agent configuration and observation-loop recovery.

No query labels, model requests, or solver scoring live in this module.
Historical frozen bundles retain their original prompt unless explicitly patched.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

PROFILE = "arc_v1"
UNUSED_TOOLS = ("task", "todowrite", "todoread", "skill", "glob", "grep", "question", "webfetch", "websearch")
OBSERVED_UNUSED_TOOLS = ("skill", "todowrite", "todoread", "grep")


def enabled(args):
    return getattr(args, "arc_efficiency_profile", "legacy") == PROFILE


def prune_observed_unused_tools(workspace: Path):
    """Hide only schemas with zero calls in the sealed recent HTTP census.

    Preserve task and glob: the census observed calls to both. This changes the
    forwarded OpenCode tool list without changing the system/task prompt.
    """
    path = workspace / "opencode.json"
    config = json.loads(path.read_text())
    permissions = config.setdefault("permission", {})
    for tool in OBSERVED_UNUSED_TOOLS:
        permissions[tool] = "deny"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return {"disabled_tools": list(OBSERVED_UNUSED_TOOLS),
            "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def install(workspace: Path, args):
    """Replace the build system prompt; preserve model settings and restrictions."""
    path = workspace / "opencode.json"
    config = json.loads(path.read_text())
    rlm = (workspace / "rlm_config.json").is_file()
    native_repl = bool(getattr(args, "rlm_native_repl_tool", False))
    atomic = bool(getattr(args, "atomic_commit_tool", False))
    prompt = (
        "You solve ARC grid transformations autonomously. Infer the rule from the demonstrations and "
        "implement one general Python function transform(grid) in solver.py. "
        "Grids are rectangular lists of lists of integers 0 through 9. Return a new grid.\n\n"
        "The workspace is ready: solver.py is the editable solution; tests.py is the "
        "immutable training verifier; arc_data.json contains {\"train\": [{\"input\": grid, "
        "\"output\": grid}, ...]}. Python, numpy and scipy are installed. "
        "Use the current working directory for shell commands and absolute paths with file tools.\n\n"
    )
    if rlm or (workspace / "arc_training_repl.py").is_file():
        prompt += (
            "A persistent Python REPL provides train, a list of dictionaries: "
            "train[i][\"input\"] and train[i][\"output\"]. Variables and imports persist. "
            "show_pair(i) prints a training pair as compact digit rows; show_grid(grid) "
            "prints any training-derived grid. Inspect examples or derived summaries as useful.\n"
        )
        if native_repl:
            prompt += "Use arc_training_repl with {\"code\": \"show_pair(0)\"}; use operation=\"state\" for an inventory.\n"
        else:
            prompt += "Run a cell with bash:\npython3 arc_training_repl.py <<'PY'\nshow_pair(0)\nPY\nUse python3 arc_training_repl.py --state for an inventory.\n"
        if rlm:
            prompt += (
                "llm_query(question, context) can ask a helper about selected training evidence; "
                "it returns content, reasoning, error and finish_reason. Up to two helper calls are available.\n"
            )
    if atomic:
        prompt += "\nUse commit_solver(source) to save the full program and receive training verification.\n"
    else:
        prompt += (
            "\nSave a candidate rule in solver.py when ready, then run python3 tests.py. "
            "You can write the program and run the verifier in one bash call. "
            "Use training feedback to revise the rule or implementation.\n"
        )
    prompt += (
        "\nTest inputs in the task message are for reasoning only. Keep them out of files, "
        "Python execution and helper calls. The host applies your saved program to them. "
        "Only training examples provide verification feedback. Choose the rule best supported by the demonstrations. "
        "Stop when the general program passes training verification."
    )
    build = config.setdefault("agent", {}).setdefault("build", {})
    build["prompt"] = prompt
    permissions = build.setdefault("permission", {})
    for tool in UNUSED_TOOLS:
        permissions[tool] = "deny"
    path.write_text(json.dumps(config, indent=2) + "\n")
    (workspace / "README.md").write_text("# ARC workspace\n\n" + prompt + "\n")
    return {"profile": PROFILE, "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "system_prompt_characters": len(prompt), "disabled_tools": list(UNUSED_TOOLS),
            "repeat_guard": {"identical_observations": 6, "window": 12, "recoveries": 1}}


def task_prompt(task, workspace, args, format_grid, *, initial_solver=None, pseudocode_entry=None):
    """Keep query grids prompt-only; avoid empty training/output headings."""
    # The absolute sandbox root is /workspace; unsandboxed diagnostics use the
    # actual directory. All supported production isolation modes use /workspace.
    root = "/workspace" if getattr(args, "opencode_sandbox", False) else str(workspace.resolve())
    parts = [f"Infer the transformation and implement transform(grid) in {root}/solver.py.",
             f"Working directory: {root}. Training pairs: {len(task.get('train', []))}."]
    for i, pair in enumerate(task.get("train", [])):
        shapes = [f"{len(pair[k])}x{len(pair[k][0])}" for k in ("input", "output")]
        parts.append(f"Training pair {i}: input {shapes[0]}, output {shapes[1]}.")
    parts.append("Training grids are available in the initialized workspace.")
    if initial_solver:
        parts.append("solver.py contains a fallible initial candidate. Verify and improve it.")
    else:
        parts.append("solver.py currently contains an unimplemented transform(grid) stub.")
    if pseudocode_entry is not None:
        parts.append("Proposed transformation from the preceding model:\n" + pseudocode_entry["pseudocode"])
    encoding = getattr(args, "board_encoding", "digits")
    if encoding != "digits":
        # This is the same legend the standard formatter uses, with no grids.
        from .opencode_arc_runner import board_prompt_header
        parts.append('\n'.join(line for line in board_prompt_header(encoding) if 'Training examples' not in line))
    for i, pair in enumerate(task.get("test", [])):
        grid = pair["input"]
        parts.append(f"Test input {i} (shape {len(grid)}x{len(grid[0])}, reasoning only):\n" +
                     format_grid(grid, encoding=encoding))
    return "\n\n".join(parts)


@contextmanager
def thinking_recovery(workspace: Path, active: bool):
    """A stalled nonthinking stage resumes with reasoning; restore exact config."""
    path = workspace / "opencode.json"
    if not active:
        yield
        return
    original = path.read_bytes()
    config = json.loads(original)
    options = config.setdefault("agent", {}).setdefault("build", {}).setdefault("options", {})
    options.setdefault("chat_template_kwargs", {})["enable_thinking"] = True
    try:
        path.write_text(json.dumps(config, indent=2) + "\n")
        yield
    finally:
        path.write_bytes(original)


def recovery_prompt(receipt):
    repeated_input = receipt.get("tool_input")
    identified_call = (
        f" Repeated call arguments{' (truncated)' if receipt.get('tool_input_truncated') else ''}: "
        f"{repeated_input}."
        if repeated_input else ""
    )
    return (
        f"The previous {receipt['tool']} call produced the same result {receipt['repeats']} times "
        f"without a solver change.{identified_call} Its result is already in this conversation. "
        "Do not repeat that unchanged call. Continue from the evidence you have; "
        "a different training-only probe or a candidate in solver.py may be useful. "
        "Verify a candidate with python3 tests.py."
    )


def stage_prompt(name, original, args):
    if enabled(args) and name == 'no_write_rescue':
        return ("Save your current transformation hypothesis as transform(grid) in solver.py and "
                "check it with python3 tests.py. A provisional program can be refined using the "
                "training feedback. The workspace and REPL are already initialized.")
    return original


class RepeatedObservationGuard:
    """Incrementally detect identical completed observations, not arbitrary turns.

    Solver changes reset history. Changed tool output is a distinct observation.
    Duplicate event delivery is ignored. Mutation tools are excluded. A receipt
    identifies wasted work; it is never a claim about whether an ARC task is solvable.
    """
    def __init__(self, workspace, repeats=6, window=12):
        self.workspace = Path(workspace)
        self.repeats = repeats
        self.history = deque(maxlen=window)
        self.seen = set()
        self.offset = 0
        self.fragment = b""
        self.solver_hash = self._solver_hash()

    def _solver_hash(self):
        try:
            return hashlib.sha256((self.workspace / "solver.py").read_bytes()).hexdigest()
        except OSError:
            return None

    def observe(self, event):
        part = event.get("part", event)
        if not isinstance(part, dict):
            return None
        state = part.get("state") or {}
        if not isinstance(state, dict):
            return None
        if part.get("type") != "tool" or state.get("status") not in ("completed", "error"):
            return None
        identity = part.get("callID") or part.get("id")
        if identity:
            if identity in self.seen:
                return None
            self.seen.add(identity)
        tool = part.get("tool")
        current = self._solver_hash()
        if current != self.solver_hash:
            self.history.clear()
            self.solver_hash = current
        if tool not in ("bash", "read", "glob", "grep", "arc_training_repl"):
            self.history.clear()
            return None
        arguments = state.get("input") or {}
        if not isinstance(arguments, dict):
            return None
        # Descriptions have no effect on a tool's actual operation.
        arguments = {k: v for k, v in arguments.items() if k != "description"}
        output = state.get("output") or state.get("error") or ""
        if tool in ("bash", "arc_training_repl"):
            # Ignore the REPL's clock/cell counter, but retain its stable state
            # inventory. A cell can make progress without printing anything or
            # changing solver.py (for example, by building a list in the REPL).
            try:
                cell = json.loads(output)
                if "stdout" in cell and "error" in cell:
                    output = {"stdout": cell["stdout"], "error": cell["error"]}
                    for key in ("variables", "omitted_variables", "live_train_length",
                                "training_source_sha256"):
                        if key in cell:
                            output[key] = cell[key]
            except (TypeError, ValueError):
                pass
        fingerprint = hashlib.sha256(json.dumps([tool, arguments, output], sort_keys=True).encode()).hexdigest()
        self.history.append(fingerprint)
        count = self.history.count(fingerprint)
        if count >= self.repeats:
            # Identify the exact stalled call in the same-session recovery.
            # Keep the payload bounded: it may contain a large REPL cell.
            tool_input = json.dumps(arguments, sort_keys=True, ensure_ascii=True)
            return {"tool": tool, "repeats": count, "window": len(self.history),
                    "observation_sha256": fingerprint, "solver_sha256": current,
                    "tool_input": tool_input[:600] + ("..." if len(tool_input) > 600 else ""),
                    "tool_input_truncated": len(tool_input) > 600,
                    "tool_input_sha256": hashlib.sha256(tool_input.encode()).hexdigest()}
        return None

    def poll(self, path):
        try:
            with Path(path).open("rb") as stream:
                stream.seek(self.offset)
                chunk = stream.read()
                self.offset = stream.tell()
        except FileNotFoundError:
            return None
        lines = (self.fragment + chunk).split(b"\n")
        self.fragment = lines.pop()
        for line in lines:
            try:
                event = json.loads(line)
                if isinstance(event, dict):
                    receipt = self.observe(event)
                    if receipt:
                        return receipt
            except (ValueError, TypeError):
                continue
        return None
