#!/usr/bin/env python3
"""One ARCsmith (OpenCode harness) arm on holdout30 with a swappable model server.

Reuses the frozen R56 bundle's harness(), panel order, policy and scoring, so the
result is directly comparable to the R56 base arm (Qwen3.8-27B NVFP4, 9/50 in 3,582 s).
Only the vLLM server command differs. Server startup is charged to the arm clock.

Run with the R56 python and dataset env:
  ARC2_RLVR_DATASET_PATH=.../dataset_holdout30_v3 .../venv-lego/bin/python run_arcsmith_arm.py \
      --preset a3b-fp8 --output /lambda/nfs/.../runs/arcsmith_a3b_h30_v1
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

BUNDLE = Path("/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_corrected_checkpoint74_r56_20260923/bundle")
sys.path.insert(0, str(BUNDLE / "rlvr"))
import run_arc2_model_comparison_20260923 as R  # noqa: E402
from rlvr_core import DATA, validate_development, write_json  # noqa: E402

PRESETS = {
    # Same as R56 base, for a replication control.
    "q27-nvfp4": {"model": str(R.BASE), "args": ["--quantization", "compressed-tensors",
                  "--speculative-config", '{"method":"mtp","num_speculative_tokens":2}']},
    "a3b-fp8": {"model": "/lambda/nfs/east-3/arc2026-drm/models/Qwen3.6-35B-A3B-995ad96e",
                "args": ["--quantization", "fp8", "--language-model-only",
                         "--speculative-config", '{"method":"mtp","num_speculative_tokens":2}']},
    "a3b-fp8-nomtp": {"model": "/lambda/nfs/east-3/arc2026-drm/models/Qwen3.6-35B-A3B-995ad96e",
                      "args": ["--quantization", "fp8", "--language-model-only"]},
}


def server_command(name, preset, image, max_seqs):
    p = PRESETS[preset]
    return ["sudo", "docker", "run", "-d", "--name", name, "--label", "arc2.owner=" + name,
            "--gpus", "all", "--ipc=host", "--network", "host", "-e", "HF_HUB_OFFLINE=1",
            "-v", p["model"] + ":/models/current:ro", "-v", "/var/cache/arc-qwen38-vllm:/root/.cache/vllm",
            image, "--model", "/models/current", "--served-model-name", "qwen38-nvfp4",
            "--host", "127.0.0.1", "--port", "18081", "--max-model-len", "262144",
            "--kv-cache-memory-bytes", "42949672960", "--enable-prefix-caching",
            "--max-num-batched-tokens", "32768", "--max-num-seqs", str(max_seqs),
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
            "--generation-config", "vllm", "--override-generation-config", json.dumps(R.POLICY["sampling"]),
            *p["args"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seconds", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=2026092301)
    ap.add_argument("--image", default=R.IMAGE)
    ap.add_argument("--concurrency", type=int, default=15)
    ap.add_argument("--challenges", type=Path, help="override panel (default: R56 holdout30)")
    ap.add_argument("--solutions", type=Path)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=False)
    if args.challenges:
        panel, gold = json.loads(args.challenges.read_text()), json.loads(args.solutions.read_text())
        panel = {k: {"train": v["train"], "test": [{"input": t["input"]} for t in v["test"]]} for k, v in panel.items()}
    else:
        _, panel, gold = validate_development(DATA)
    panel = dict(sorted(panel.items(), key=lambda item: (-len(item[1]["test"]), item[0])))
    name = f"arcsmith-arm-{args.preset}-{int(time.time())}"
    cmd = server_command(name, args.preset, args.image, args.concurrency)
    write_json(args.output / "SERVER_COMMAND.json", cmd)
    started = time.monotonic()
    deadline = started + args.seconds
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        while True:
            if time.monotonic() > started + 1200:
                raise TimeoutError("server startup exceeded 20 minutes")
            state = subprocess.check_output(["sudo", "docker", "inspect", "-f", "{{.State.Running}}", name],
                                            text=True).strip()
            if state != "true":
                raise RuntimeError("model server exited during startup")
            try:
                R.models()
                break
            except OSError:
                time.sleep(3)
        ready = time.monotonic() - started
        print(f"server ready after {ready:.0f}s", flush=True)
        score, execution, capture = R.harness(args.output / "eval", BUNDLE, panel, gold, "qwen38-nvfp4",
                                              deadline - time.monotonic() - 20, args.concurrency, args.seed)
    finally:
        R.stop_container(name, args.output)
    charged = time.monotonic() - started
    score.update(preset=args.preset, concurrency=args.concurrency, server_ready_seconds=ready, charged_seconds=charged,
                 correct_outputs_per_hour=score["correct_top2"] * 3600 / charged)
    write_json(args.output / "SCORE.json", score)
    hits = sorted((r["task_id"], r["test_index"]) for r in score["rows"] if r["top2"])
    print(json.dumps({"preset": args.preset, "top2": score["correct_top2"], "outputs": score["total_outputs"],
                      "charged_seconds": round(charged), "hits": hits, "tokens": score.get("tokens")}))


if __name__ == "__main__":
    main()
