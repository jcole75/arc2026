import json
import glob
from pathlib import Path

labels = ["0_base", "1_ttt1", "2_rl1", "3_ttt2", "4_rl2"]
summary = []

for label in labels:
    files = sorted(glob.glob(f"test_reports/codet5_small_alternating_ttt_rl_20260725_{label}_*.json"))
    if not files:
        print(f"Missing report for {label}")
        continue
    f = files[-1]
    data = json.loads(Path(f).read_text())
    comb = data["combinations"][0]
    score = comb.get("score", {})

    top1_solved = len(score.get("top1_solved_task_ids", []))
    top2_solved = len(score.get("top2_solved_task_ids", []))
    topmax_solved = len(score.get("top_max_solved_task_ids", []))
    attempted = len(score.get("attempted_task_ids", []))

    top1_acc = top1_solved / attempted if attempted > 0 else 0.0
    top2_acc = top2_solved / attempted if attempted > 0 else 0.0
    topmax_acc = topmax_solved / attempted if attempted > 0 else 0.0
    pix1 = score.get("pixel_accuracy_top1", 0.0)
    pix2 = score.get("pixel_accuracy_top2", 0.0)

    summary.append({
        "label": label,
        "top1_solved": top1_solved,
        "top2_solved": top2_solved,
        "topmax_solved": topmax_solved,
        "attempted": attempted,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "topmax_acc": topmax_acc,
        "pix1": pix1,
        "pix2": pix2,
        "report": f,
    })

print("=" * 95)
print(f"{'Stage Label':<12} | {'Top-1 Solved':<12} | {'Top-2 Solved':<12} | {'Top-Max Solved':<14} | {'Top-1 Acc':<10} | {'Top-2 Acc':<10} | {'Top-Max Acc':<10}")
print("=" * 95)
for s in summary:
    lbl = s['label']
    t1_str = f"{s['top1_solved']}/{s['attempted']}"
    t2_str = f"{s['top2_solved']}/{s['attempted']}"
    tm_str = f"{s['topmax_solved']}/{s['attempted']}"
    t1_acc = f"{s['top1_acc']:.4f}"
    t2_acc = f"{s['top2_acc']:.4f}"
    tm_acc = f"{s['topmax_acc']:.4f}"
    print(f"{lbl:<12} | {t1_str:<12} | {t2_str:<12} | {tm_str:<14} | {t1_acc:<10} | {t2_acc:<10} | {tm_acc:<10}")
print("=" * 95)

out_path = Path("work/codet5_small_alternating_ttt_rl_20260725/summary_repaired.json")
out_path.write_text(json.dumps(summary, indent=2))
print(f"Saved repaired summary to {out_path}")
