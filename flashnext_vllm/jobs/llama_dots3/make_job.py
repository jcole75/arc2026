#!/usr/bin/env python3
"""Assemble the flat upload folder for the llama_dots3 box job: _job/ (gitignored)."""
import shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
FILES = {"run.sh": HERE / "run.sh", "sweep.sh": HERE / "sweep.sh", "reap.sh": HERE / "reap.sh", "bench2.sh": HERE / "bench2.sh", "bench3.sh": HERE / "bench3.sh", "bench4_dsv4.sh": HERE / "bench4_dsv4.sh", "llama_graph_dots3.patch": HERE / "llama_graph_dots3.patch",
         "gguf_prune_experts.py": REPO / "flashnext_vllm/arc2vllm/gguf_prune_experts.py", "throughput.py": HERE / "throughput.py", "direct_arm.py": REPO / "scripts/direct_arm.py",
         "arcprize_system_prompt.txt": REPO / "scripts/arcprize_system_prompt.txt",
         "eval_challenges.json": REPO / "data/arc-agi-2_evaluation_challenges.json",
         "eval_solutions.json": REPO / "data/arc-agi-2_evaluation_solutions.json",
         "panel_v60.json": REPO / "flashnext_vllm/jobs/fnx_acc_k340/harness/panel_v60.json",
         "dots3_bias_l1.json": HERE / "dots3_bias_l1.json"}
out = HERE / "_job"; shutil.rmtree(out, ignore_errors=True); out.mkdir()
for n, s in FILES.items(): (out / n).write_bytes(s.read_bytes())
print(out, len(FILES), "files")
