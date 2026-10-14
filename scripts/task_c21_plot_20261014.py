#!/usr/bin/env python3
"""Plot C21 timing/capacity receipts without reading or scoring predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from task_c21_analyze_20261014 import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--remote-dir", type=Path)
    args = parser.parse_args()
    remote = args.remote_dir or args.root / "evidence/remote"
    output = args.root / "analysis"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    colors = {"eagle_n24": "#1768ad", "nospec_n24": "#6b6b6b", "eagle_n16": "#20804c"}
    names = {"eagle_n24": "EAGLE, 24 client streams", "nospec_n24": "No spec, 24 client streams",
             "eagle_n16": "EAGLE, 16 client streams"}
    receipts = []
    pools = []
    for name in ("eagle_n24", "nospec_n24", "eagle_n16"):
        directory = remote / "runs" / name
        if not (directory / "metrics.jsonl").exists():
            continue
        command = json.loads((directory / "command.json").read_text())
        info_path=directory / "server_info_before.json"
        if info_path.exists():
            info=json.loads(info_path.read_text())
            pools.append(name+": "+str(info.get("max_total_num_tokens", "unknown")))
        finish = json.loads((directory / "finished.json").read_text()) if (directory / "finished.json").exists() else {}
        start = command["started_unix"]
        end = start + command["planned_seconds"]
        rows = [json.loads(s) for s in (directory / "metrics.jsonl").read_text().splitlines() if s.strip()]
        pairs = [(r["unix"], metrics(r.get("metrics", ""))) for r in rows
                 if "error" not in r and start <= r["unix"] <= end]
        valid = [(t, m) for t, m in pairs if "decode_tokens" in m]
        label = names[name] + (" (partial)" if not finish.get("complete_duration") else "")
        x, speed = [], []
        left = 0
        for right, (t, m) in enumerate(valid):
            while left + 1 < right and t - valid[left + 1][0] >= 60:
                left += 1
            old_t, old_m = valid[left]
            delta = m["decode_tokens"] - old_m["decode_tokens"]
            if t > old_t and delta >= 0:
                x.append((t - start) / 60)
                speed.append(delta / (t - old_t))
        axes[0, 0].plot(x, speed, color=colors[name], label=label, linewidth=1.7)
        for axis, key in ((axes[0, 1], "spec_accept_length"), (axes[1, 0], "full_token_usage"),
                          (axes[1, 1], "num_running_reqs")):
            if key == "spec_accept_length" and name == "nospec_n24":
                continue
            values = [(t, m["sglang:" + key]) for t, m in pairs if "sglang:" + key in m]
            axis.plot([(t - start) / 60 for t, _ in values], [v for _, v in values], color=colors[name], linewidth=1.5)
        values = [(t, m["sglang:num_queue_reqs"]) for t, m in pairs if "sglang:num_queue_reqs" in m]
        axes[1, 1].plot([(t - start) / 60 for t, _ in values], [v for _, v in values], color=colors[name], linestyle="--", alpha=.8)
        receipts.append(dict(name=name, complete=finish.get("complete_duration", False),
                             requested_s=command["requested_seconds"], planned_s=command["planned_seconds"],
                             metrics_sha256=hashlib.sha256((directory / "metrics.jsonl").read_bytes()).hexdigest()))
    axes[0, 0].axhline(486.527230, color="#9a6420", linestyle=":", label="C10b historical: 486.53")
    axes[0, 0].axhline(361.575, color="#aa7599", linestyle=":", label="C14 historical: 361.58")
    axes[0, 0].set(title="Live decode counter rate (about 60-second intervals)", ylabel="Generated tokens / second", ylim=(0, None))
    axes[0, 0].legend(fontsize=8, loc="best")
    axes[0, 1].set(title="EAGLE acceptance length (includes bonus token)", ylabel="Tokens / verification forward", ylim=(0, 4.15))
    axes[1, 0].set(title="Full-attention KV occupancy", ylabel="Fraction of each server's token pool", ylim=(0, 1.05))
    axes[1, 1].set(title="Observed requests: running (solid), queued (dashed)", ylabel="Requests", ylim=(0, None))
    for axis in axes.flat:
        axis.set_xlabel("Minutes since each window began")
    fig.suptitle("C21b · stock SGLang 0.5.21 · official FP8 · 4×L4 · context 139264\n"
                 "fp32 SSM · 5 Mamba slots per configured request · prefill graphs off · decode graphs on", fontsize=14)
    fig.supxlabel("Timing only. Historical vLLM references use different windows/depths. "
                  "KV pools (tokens): "+"; ".join(pools)+".", fontsize=9)
    files = []
    for suffix in ("png", "svg"):
        path = output / ("c21_timing." + suffix)
        fig.savefig(path, dpi=160)
        files.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (output / "plot_receipt.json").write_text(json.dumps(dict(inputs=receipts, files=files), indent=2) + "\n")
    print(json.dumps(files))


if __name__ == "__main__":
    main()
