import contextlib
import json
import os
from pathlib import Path
import sys


try:
    from modules.augmentation_framework import CombineAugmentation, MixupAugmentation
    from modules.visuals import plot_riddle_two_rows
except ModuleNotFoundError:  # pragma: no cover - script mode fallback
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from modules.augmentation_framework import CombineAugmentation, MixupAugmentation
    from modules.visuals import plot_riddle_two_rows


ROOT = Path(__file__).resolve().parents[1]


def pick_two_tasks(data_path: str) -> tuple[dict, dict, str, str]:
    with open(data_path) as f:
        data = json.load(f)
    # Pick first two tasks deterministically
    keys = list(data.keys())
    if len(keys) < 2:
        raise RuntimeError("Need at least two tasks in dataset")
    k1, k2 = keys[0], keys[1]
    return data[k1], data[k2], k1, k2


def task_to_lists(task: dict) -> tuple[list, list, list, list]:
    train_in = [ex["input"] for ex in (task.get("train") or []) if "input" in ex]
    train_out = [ex.get("output") for ex in (task.get("train") or []) if "output" in ex]
    test_in = [ex.get("input") for ex in (task.get("test") or []) if "input" in ex]
    test_out = [ex.get("output") for ex in (task.get("test") or []) if "output" in ex]
    return train_in, train_out, test_in, test_out


def img_tag_from_task(task: dict, title: str) -> str:
    ti, to, si, so = task_to_lists(task)
    # visuals API expects train_inputs, train_outputs, test_inputs, test_outputs
    b64 = plot_riddle_two_rows(ti, to, si, so, gridlines=False, return_base64=True, max_train_pairs=6)
    return (
        f'<div class="task-section"><h3>{title}</h3>'
        f'<img src="data:image/png;base64,{b64}" alt="{title}" '
        f'class="task-image"/></div>'
    )


def nonzero_stats_for_grid_cells(grid, sizes, R, C):
    # compute per-row heights and per-col widths as used by combine grid
    row_heights = [0] * R
    col_widths = [0] * C
    for idx, s in enumerate(sizes[: R * C]):
        rr, cc = divmod(idx, C)
        row_heights[rr] = max(row_heights[rr], int(s.get("height", 0)))
        col_widths[cc] = max(col_widths[cc], int(s.get("width", 0)))
    stats = []
    r0 = 0
    for rr in range(R):
        c0 = 0
        for cc in range(C):
            h = row_heights[rr]
            w = col_widths[cc]
            block = [row[c0 : c0 + w] for row in grid[r0 : r0 + h]]
            nz = sum(v != 0 for row in block for v in row)
            tot = sum(1 for row in block for v in row)
            stats.append((nz, tot))
            c0 += w
        r0 += row_heights[rr]
    return stats


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def main():
    out_dir = ROOT / "combine_augmentation_test"
    ensure_dir(out_dir)
    data_path = ROOT / "data" / "arc-agi-1-5_challenges.json"
    with open(data_path) as f:
        data = json.load(f)
    task_ids = list(data.keys())[:6]  # first 6 tasks for preview

    ca = CombineAugmentation()
    ma_add = MixupAugmentation()  # default overlay from config
    # Second mixup instance with replace_nonzero for comparison
    ma_rep = MixupAugmentation()
    with contextlib.suppress(Exception):
        ma_rep.overlay_mode = "replace_nonzero"

    # Build multiple combine previews per task
    combine_methods = [
        ("grid_2x2", 4),
        ("color_separator_horizontal", 3),
        ("color_separator_vertical", 3),
        ("horizontal", 3),
        ("vertical", 3),
    ]

    html = [
        "<!DOCTYPE html>",
        '<html><head><meta charset="utf-8"/>',
        "<title>Combine & Mixup Augmentation Preview (Large)</title>",
        (
            "<style>"
            "body{font-family: Arial, sans-serif;}"
            " .row{display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap;}"
            " .task-section{flex:1 1 45%;text-align:center;margin-bottom:20px;}"
            " .task-image{max-width:100%;height:auto;border:1px solid #ddd;padding:6px;border-radius:6px;}"
            "</style>"
        ),
        "</head><body>",
        f"<h1>Augmentation Preview (Large)</h1><p>Dataset: {data_path.name} | Tasks: {', '.join(task_ids)}</p>",
    ]

    for tid in task_ids:
        task_a = data[tid]
        html.append(f"<h2>Task {tid}</h2>")
        # Combine variants
        for m, k in combine_methods:
            # Prefer deterministic build to avoid random shortfall
            res = ca._create_combined_task(task_a, k, m, augment_train_pairs=True)
            if res and res[0]:
                ct, sizes, transforms = res
            else:
                # Fallback via public API once
                ct_list, _ = ca.augment(task_a, 1, method=m, num_to_combine=k)
                ct = ct_list[0] if ct_list else None
                sizes = res[1] if res else []
                transforms = res[2] if res else []
            html.append('<div class="row">')
            html.append(img_tag_from_task(task_a, f"Original {tid}"))
            if ct:
                # Try to display stats/shifts when grid_2x2
                cap = f"Combined ({m})"
                if m == "grid_2x2" and sizes:
                    stats = nonzero_stats_for_grid_cells(ct["test"][0]["input"], sizes, 2, 2)
                    nz_info = ", ".join(f"c{i + 1}:{nz}/{tot}" for i, (nz, tot) in enumerate(stats))
                    # List simple transform params
                    shifts = [t.get("params", 0) for t in (transforms or [])]
                    cap += f" — cells NZ {nz_info}; shifts {shifts}"
                html.append(img_tag_from_task(ct, cap))
            else:
                html.append(f'<div class="task-section"><h3>Combined ({m})</h3><p>Failed to generate.</p></div>')
            html.append("</div>")

    # Mixup previews across pairs (first three pairs)
    html.append("<h2>Mixup (Aligned Overlay) Samples</h2>")
    pairs = [(task_ids[i], task_ids[(i + 1) % len(task_ids)]) for i in range(min(3, len(task_ids)))]
    for a_id, b_id in pairs:
        task_a, task_b = data[a_id], data[b_id]
        ma_add.set_task_pool([task_b])
        ma_rep.set_task_pool([task_b])
        mix_add, dec_add = ma_add.augment(task_a, 2)
        mix_rep, dec_rep = ma_rep.augment(task_a, 2)
        html.append(f"<h3>{a_id} + {b_id}</h3>")
        # Show add_mod overlay
        for idx in range(2):
            html.append('<div class="row">')
            html.append(img_tag_from_task(task_a, f"Original {a_id}"))
            if idx < len(mix_add):
                align = dec_add[idx].get("alignment", "unknown") if idx < len(dec_add) else "unknown"
                html.append(img_tag_from_task(mix_add[idx], f"Mixup add_mod ({align})"))
            else:
                html.append('<div class="task-section"><h3>Mixup add_mod</h3><p>Failed to generate.</p></div>')
            html.append("</div>")
        # Show replace_nonzero overlay
        for idx in range(2):
            html.append('<div class="row">')
            html.append(img_tag_from_task(task_a, f"Original {a_id}"))
            if idx < len(mix_rep):
                align = dec_rep[idx].get("alignment", "unknown") if idx < len(dec_rep) else "unknown"
                html.append(img_tag_from_task(mix_rep[idx], f"Mixup replace_nonzero ({align})"))
            else:
                html.append('<div class="task-section"><h3>Mixup replace_nonzero</h3><p>Failed to generate.</p></div>')
            html.append("</div>")

    html.append("</body></html>")

    out_path = out_dir / "combine_and_mixup_preview_large.html"
    with open(out_path, "w") as f:
        f.write("\n".join(html))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
