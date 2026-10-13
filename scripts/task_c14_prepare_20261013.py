#!/usr/bin/env python3
"""Freeze C14 label-free inputs and the exact candidate notebook source/argv."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = Path(__file__).resolve().parents[1]
ROOT = Path("/root/task_c10")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path):
    notebook = json.loads(path.read_text())
    settings = runner = template = command_node = None
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if source.startswith("%%writefile"):
            first, body = source.split("\n", 1)
            if first.endswith("/direct_arm.py"):
                runner = body
            elif first.endswith("/arcprize_system_prompt.txt"):
                template = body
            continue
        if cell.get("cell_type") != "code":
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SETTINGS" for t in node.targets):
                settings = ast.literal_eval(node.value)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "start_server":
                selected = []
                for child in node.body:
                    if isinstance(child, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "cmd" for t in child.targets):
                        selected.append(child)
                    elif isinstance(child, ast.If) and any(isinstance(x, ast.AugAssign) and isinstance(x.target, ast.Name) and x.target.id == "cmd" for x in ast.walk(child)):
                        selected.append(child)
                command_node = ast.Module(body=selected, type_ignores=[])
    if any(x is None for x in (settings, runner, template, command_node)):
        raise RuntimeError("candidate notebook extraction incomplete")
    context = {"sys": sys, "json": json, "SETTINGS": settings,
               "model_root": ROOT / "model", "SERVER_PORT": settings["server_port"],
               "MODEL_ID": settings["served_model_name"]}
    exec(compile(command_node, str(path), "exec"), context)
    command = context["cmd"]
    command[0] = "python3"
    return settings, runner, template, command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    candidate = BASE / "notebooks/arc2026-27b-only-promptorder-n24-flashinfer-v030-20261013.ipynb"
    auto = BASE / "notebooks/arc2026-27b-only-promptorder-n24-auto-v030-20261013.ipynb"
    settings, runner, template, command = extract(candidate)
    auto_settings, auto_runner, auto_template, auto_command = extract(auto)
    if runner != auto_runner or template != auto_template:
        raise RuntimeError("candidate and auto notebook workloads differ")
    challenges = BASE / "data/arc-agi-2_evaluation_challenges.json"
    panel = json.loads(challenges.read_text())
    if len(panel) != 120 or sum(len(x["test"]) for x in panel.values()) != 172:
        raise RuntimeError("unexpected eval120 membership")
    if any("output" in row for task in panel.values() for row in task["test"]):
        raise RuntimeError("challenge file exposes test labels")
    shutil.copyfile(challenges, out / "challenges.json")
    (out / "direct_arm.py").write_text(runner)
    (out / "arcprize_system_prompt.txt").write_text(template)
    (out / "notebook_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    (out / "auto_notebook_settings.json").write_text(json.dumps(auto_settings, indent=2) + "\n")
    b = list(command)
    b[b.index("--attention-backend") + 1] = "TRITON_ATTN"
    spec_index = b.index("--speculative-config") + 1
    spec = json.loads(b[spec_index]); spec["attention_backend"] = "TRITON_ATTN"
    b[spec_index] = json.dumps(spec)
    for name, argv, seconds, seeds in [("A_flashinfer", command, 40680, [20261013, 20261014]),
                                        ("B_triton_fp8", b, 32400, [20261013])]:
        (out / f"{name}.json").write_text(json.dumps({"name": name, "server_argv": argv,
                "seconds": seconds, "seeds": seeds, "settings": settings}, indent=2) + "\n")
    sources = [candidate, auto, BASE / "scripts/direct_arm.py", challenges,
               out / "direct_arm.py", out / "arcprize_system_prompt.txt"]
    manifest = {"task": "C14", "tasks": 120, "outputs": 172, "test_labels_absent": True,
                "source_sha256": {str(x): digest(x) for x in sources},
                "auto_server_argv": auto_command, "candidate_server_argv": command,
                "workload_source": "exact notebook-embedded direct_arm.py",
                "second_guess": settings["direct_second_guess"],
                "phase_clock_heuristic": "disabled to retain requested 102400 cap; controller enforces wall clock"}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
