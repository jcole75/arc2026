#!/usr/bin/env python3
"""
Test script for mixup_combine augmentation: encode → decode → vote with visualization.

Usage: python -m src.tests.test_mixup_combine_decoder_voting [--num-tasks N] [--output-dir DIR]
"""

import argparse
import copy
import json
from pathlib import Path
import sys


# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import matplotlib

from src.modules.augmentation_framework import AugmentationManager
from src.modules.config import get_data_path
from src.modules.data_loader import load_data


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.modules.implicit_grid_reporting import write_reports_index
from src.modules.visuals import plot_riddle_two_rows


def _load_tasks(limit: int):
    """Load up to `limit` tasks from configured dataset; fallback to bundled test_data.json."""
    try:
        data_path = get_data_path()
        data = load_data(data_path, limit=limit)
        if data:
            return data
    except Exception:
        pass
    # Fallback to tiny sample
    fallback = Path("src/tests/test_data.json")
    with open(fallback) as f:
        js = json.load(f)
    # Trim to requested limit
    keys = list(js.keys())[: max(1, limit)]
    return {k: js[k] for k in keys}


def grid_to_image(grid, cell_size=20):
    try:
        import base64
        import io

        if not grid or not grid[0]:
            fig, ax = plt.subplots(figsize=(1, 1))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, "Empty", ha="center", va="center")
            buffer = io.BytesIO()
            plt.savefig(buffer, format="png", bbox_inches="tight", dpi=50)
            plt.close(fig)
            return base64.b64encode(buffer.getvalue()).decode()
        colors = [
            "#000000",
            "#0074D9",
            "#FF4136",
            "#2ECC40",
            "#FFDC00",
            "#AAAAAA",
            "#F012BE",
            "#FF851B",
            "#7FDBFF",
            "#870C25",
        ]
        h, w = len(grid), len(grid[0])
        fig, ax = plt.subplots(figsize=(w * cell_size / 100, h * cell_size / 100))
        color_array = np.zeros((h, w, 3))
        for i in range(h):
            for j in range(w):
                cv = grid[i][j] % 10
                hc = colors[cv]
                color_array[i, j] = [int(hc[1:3], 16) / 255.0, int(hc[3:5], 16) / 255.0, int(hc[5:7], 16) / 255.0]
        ax.imshow(color_array)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        buffer = io.BytesIO()
        plt.savefig(buffer, format="png", bbox_inches="tight", dpi=100)
        plt.close(fig)
        import base64

        return base64.b64encode(buffer.getvalue()).decode()
    except Exception as e:
        print(f"Error creating grid image: {e}")
        return ""


def perform_grid_based_voting(grid_predictions):
    if not grid_predictions:
        return [], {}
    votes = {}
    for g in grid_predictions:
        t = tuple(tuple(r) for r in g)
        votes[t] = votes.get(t, 0) + 1
    if not votes:
        return [], {}
    best = max(votes, key=lambda k: votes[k])
    out = [list(r) for r in best]
    return out, {
        "winning_votes": votes[best],
        "total_predictions": len(grid_predictions),
        "unique_grids": len(votes),
        "all_vote_counts": votes,
    }


def test_mixup_combine_encode_decode(task, method, num_combine, task_pool, task_id="test"):
    print("\n=== Mixup-Combine Encode→Decode ===")
    print(f"Method={method} K={num_combine}")
    mgr = AugmentationManager()
    mgr.set_task_pool_for_mixup(list(task_pool.values()))
    aug = mgr.augmentations.get("mixup_combine")
    if not aug:
        print("ERROR: mixup_combine augmentation not found")
        return None

    # Encode
    print("Step 1: encoding...")
    tasks, decs = aug.augment(task, 1, method=method, num_to_combine=num_combine)
    if not tasks:
        print("  ✗ Failed to create combined task")
        return None
    ct, dec = tasks[0], decs[0]
    cti = ct["test"][0]["input"]
    print(f"  ✓ Combined dims: {len(cti)}x{len(cti[0])}")

    # Mock prediction
    print("Step 2: simulate prediction...")
    if "output" in ct["test"][0]:
        pred = ct["test"][0]["output"]
        print("  ✓ Using actual combined output")
    else:
        pred = copy.deepcopy(cti)
        for i in range(len(pred)):
            for j in range(len(pred[i])):
                pred[i][j] = (pred[i][j] + 1) % 10
        print("  ✓ Created color-shifted mock prediction")

    # Decode
    print("Step 3: decoding...")
    decoded, _ = aug.apply_decoder_multi_task(pred, dec)
    if not decoded:
        print("  ✗ Decoding failed")
        return None
    print(f"  ✓ Decoded {len(decoded)} parts")

    # Validate sizes
    ok = True
    for i, (g, s) in enumerate(zip(decoded, dec.get("original_sizes", []), strict=False)):
        h, w = len(g), (len(g[0]) if g else 0)
        eh, ew = s.get("height", 0), s.get("width", 0)
        if (h, w) != (eh, ew):
            print(f"    ✗ Part {i}: got {w}x{h} expected {ew}x{eh}")
            ok = False
        else:
            print(f"    ✓ Part {i}: {w}x{h}")

    return {
        "original_task": task,
        "combined_task": ct,
        "decoder": dec,
        "mock_prediction": pred,
        "decoded_grids": decoded,
        "validation_passed": ok,
    }


def test_mixup_combine_voting(task, method, num_combine, num_predictions, task_pool):
    print("\n=== Mixup-Combine Voting ===")
    mgr = AugmentationManager()
    mgr.set_task_pool_for_mixup(list(task_pool.values()))
    aug = mgr.augmentations.get("mixup_combine")
    tasks, decs = aug.augment(task, 1, method=method, num_to_combine=num_combine)
    if not tasks:
        print("  ✗ Failed to generate combined task for voting")
        return None
    ct, dec = tasks[0], decs[0]
    base = ct["test"][0]["input"]
    all_decoded = []
    for k in range(num_predictions):
        mock = copy.deepcopy(base)
        for i in range(len(mock)):
            for j in range(len(mock[i])):
                mock[i][j] = (mock[i][j] + (k + 1)) % 10
        dec_k, _ = aug.apply_decoder_multi_task(mock, dec)
        if dec_k:
            all_decoded.append(dec_k)
            print(f"  ✓ Decoded pred {k + 1}: {len(dec_k)} parts")
        else:
            print(f"  ✗ Decode failed for pred {k + 1}")
    if not all_decoded:
        return None
    # Vote per split index
    voted = []
    details = []
    num_parts = len(all_decoded[0])
    for idx in range(num_parts):
        preds = [d[idx] for d in all_decoded if idx < len(d)]
        vg, info = perform_grid_based_voting(preds)
        voted.append(vg)
        details.append({"grid": vg, "vote_info": info})
        print(
            "    Voted part {idx + 1}: "
            f"{len(vg)}x{len(vg[0]) if vg else 0} (won {info.get('winning_votes', 0)}/"
            f"{info.get('total_predictions', len(preds))})"
        )
    return {
        "all_decoded_predictions": all_decoded,
        "voted_predictions": voted,
        "vote_details": details,
        "decoder": dec,
    }


def create_html(encode_res, vote_res, task_id, out_dir):
    if not encode_res or not vote_res:
        return None
    orig = encode_res["original_task"]
    comb = encode_res["combined_task"]
    pred = encode_res["mock_prediction"]
    decoded = encode_res["decoded_grids"]
    dec = encode_res["decoder"]

    # Images
    oi = [ex["input"] for ex in orig.get("train", [])]
    oo = [ex["output"] for ex in orig.get("train", [])]
    oti = [ex["input"] for ex in orig.get("test", [])]
    oto = [ex.get("output", []) for ex in orig.get("test", [])]
    ci = [ex["input"] for ex in comb.get("train", [])]
    co = [ex["output"] for ex in comb.get("train", [])]
    cti = [ex["input"] for ex in comb.get("test", [])]
    cto = [ex.get("output", []) for ex in comb.get("test", [])]
    orig_img = plot_riddle_two_rows(oi, oo, oti, oto, gridlines=True, return_base64=True, max_train_pairs=3)
    comb_img = plot_riddle_two_rows(ci, co, cti, cto, gridlines=True, return_base64=True, max_train_pairs=3)
    # Visualize as model OUTPUT (single board)
    pred_img = plot_riddle_two_rows([], [], [], [pred], gridlines=True, return_base64=True)
    dec_img = plot_riddle_two_rows([], [], decoded, [], gridlines=True, return_base64=True)

    sections = []
    sections.append(f"""
    <div class='test-section'>
        <h3>Mixup-Combine Encode→Decode</h3>
        <div class='pipeline-flow'>
            <div class='step'>
                <h4>1. Original</h4>
                <img src='data:image/png;base64,{orig_img}' class='task-image'>
            </div>
            <div class='arrow'>→</div>
            <div class='step'>
                <h4>2. Combined ({dec.get("method", "?")})</h4>
                <img src='data:image/png;base64,{comb_img}' class='task-image'>
            </div>
            <div class='arrow'>→</div>
            <div class='step'>
                <h4>3. Mock Prediction</h4>
                <img src='data:image/png;base64,{pred_img}' class='task-image'>
            </div>
            <div class='arrow'>→</div>
            <div class='step'>
                <h4>4. Decoded</h4>
                <img src='data:image/png;base64,{dec_img}' class='task-image'>
            </div>
        </div>
        <div class='test-results'>
            <ul>
                <li><strong>Validation:</strong> {"✓ Passed" if encode_res["validation_passed"] else "✗ Failed"}</li>
                <li><strong>Combinations:</strong> {dec.get("num_combined", "?")}</li>
            </ul>
        </div>
    </div>
    """)

    # Voting results
    all_preds = vote_res["all_decoded_predictions"]
    voted = vote_res["voted_predictions"]
    sections.append("<div class='test-section'><h3>Voting Across Predictions</h3>")
    for pi, pred_set in enumerate(all_preds):
        img = plot_riddle_two_rows([], [], pred_set, [], gridlines=True, return_base64=True)
        sections.append(
            f"<h4>Decoded Prediction {pi + 1}</h4><img src='data:image/png;base64,{img}' class='task-image'>"
        )
    vimg = plot_riddle_two_rows([], [], voted, [], gridlines=True, return_base64=True)
    sections.append(f"<h4>Voted Result</h4><img src='data:image/png;base64,{vimg}' class='task-image'></div>")

    css = """
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .pipeline-flow { display:flex; gap:10px; align-items:center; }
        .step { flex:1; text-align:center; min-width:200px; }
        .arrow { font-size:24px; font-weight:bold; color:#007bff; }
        .task-image { max-width:100%; border:1px solid #ddd; border-radius:4px; }
        .test-section { margin: 20px 0; }
        .test-results { background:#f8f9fa; padding:10px; border-radius:4px; }
    </style>
    """

    html = f"""
    <!DOCTYPE html>
    <html><head><meta charset='utf-8'><title>Mixup-Combine Test - {task_id}</title>{css}</head>
    <body>
        <h1>Mixup-Combine Augmentation: Decoder & Voting</h1>
        <p>Task: {task_id}</p>
        {"".join(sections)}
    </body></html>
    """
    outp = Path(out_dir)
    outp.mkdir(exist_ok=True)
    out_file = outp / f"mixup_combine_{task_id}.html"
    out_file.write_text(html, encoding="utf-8")
    return str(out_file)


def main():
    parser = argparse.ArgumentParser(description="Test mixup_combine decoder & voting")
    parser.add_argument("--num-tasks", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="mixup_combine_decoder_voting_test")
    args = parser.parse_args()

    tasks = _load_tasks(args.num_tasks)
    if not tasks:
        print("No tasks available")
        return 1
    task_ids = list(tasks.keys())[: args.num_tasks]
    print(f"Loaded tasks: {task_ids}")

    methods = ["horizontal", "vertical", "color_separator_horizontal", "color_separator_vertical", "grid"]

    reports = []
    for tid in task_ids:
        task = tasks[tid]
        for m in methods:
            enc = test_mixup_combine_encode_decode(task, m, 2, tasks, tid)
            vote = test_mixup_combine_voting(task, m, 2, 3, tasks)
            if enc and vote:
                rep = create_html(enc, vote, f"{tid}_{m}", args.output_dir)
                if rep:
                    print(f"✓ Report: {rep}")
                    reports.append(rep)

    print(f"\nSummary: {len(reports)} reports written to {args.output_dir}")
    try:
        idx = write_reports_index(args.output_dir, title="Mixup-Combine Decoder & Voting Reports")
        print(f"Index: {idx}")
    except Exception as e:
        print(f"Could not write index: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
