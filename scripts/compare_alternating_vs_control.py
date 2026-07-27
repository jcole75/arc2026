import json
import glob
from pathlib import Path

def parse_report(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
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

    return {
        "top1_solved": top1_solved,
        "top2_solved": top2_solved,
        "topmax_solved": topmax_solved,
        "attempted": attempted,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "topmax_acc": topmax_acc,
        "report": f
    }

print("=" * 115)
print(f"{'Step Budget':<12} | {'Condition':<28} | {'Top-1 Solved':<12} | {'Top-2 Solved':<12} | {'Top-Max Solved':<14} | {'Top-1 Acc':<10} | {'Top-2 Acc':<10}")
print("=" * 115)

base = parse_report("test_reports/codet5_small_alternating_ttt_rl_20260725_0_base_*.json")
b_t1 = f"{base['top1_solved']}/{base['attempted']}"
b_t2 = f"{base['top2_solved']}/{base['attempted']}"
b_tm = f"{base['topmax_solved']}/{base['attempted']}"
print(f"{'Step 0':<12} | {'Base Model (0 steps)':<28} | {b_t1:<12} | {b_t2:<12} | {b_tm:<14} | {base['top1_acc']:<10.4f} | {base['top2_acc']:<10.4f}")

print("-" * 115)
# Step 100
alt_100 = parse_report("test_reports/codet5_small_alternating_ttt_rl_20260725_1_ttt1_*.json")
ctrl_100 = parse_report("test_reports/codet5_small_ttt_only_control_20260725_ctrl_ttt100_*.json")
a1_t1 = f"{alt_100['top1_solved']}/{alt_100['attempted']}"
a1_t2 = f"{alt_100['top2_solved']}/{alt_100['attempted']}"
a1_tm = f"{alt_100['topmax_solved']}/{alt_100['attempted']}"
c1_t1 = f"{ctrl_100['top1_solved']}/{ctrl_100['attempted']}"
c1_t2 = f"{ctrl_100['top2_solved']}/{ctrl_100['attempted']}"
c1_tm = f"{ctrl_100['topmax_solved']}/{ctrl_100['attempted']}"

print(f"{'Step 100':<12} | {'Alternating Stage 1 (TTT-1)':<28} | {a1_t1:<12} | {a1_t2:<12} | {a1_tm:<14} | {alt_100['top1_acc']:<10.4f} | {alt_100['top2_acc']:<10.4f}")
print(f"{'Step 100':<12} | {'Control Stage 1 (TTT-100)':<28} | {c1_t1:<12} | {c1_t2:<12} | {c1_tm:<14} | {ctrl_100['top1_acc']:<10.4f} | {ctrl_100['top2_acc']:<10.4f}")

print("-" * 115)
# Step 200
alt_200 = parse_report("test_reports/codet5_small_alternating_ttt_rl_20260725_2_rl1_*.json")
ctrl_200 = parse_report("test_reports/codet5_small_ttt_only_control_20260725_ctrl_ttt200_*.json")
a2_t1 = f"{alt_200['top1_solved']}/{alt_200['attempted']}"
a2_t2 = f"{alt_200['top2_solved']}/{alt_200['attempted']}"
a2_tm = f"{alt_200['topmax_solved']}/{alt_200['attempted']}"
c2_t1 = f"{ctrl_200['top1_solved']}/{ctrl_200['attempted']}"
c2_t2 = f"{ctrl_200['top2_solved']}/{ctrl_200['attempted']}"
c2_tm = f"{ctrl_200['topmax_solved']}/{ctrl_200['attempted']}"

print(f"{'Step 200':<12} | {'Alternating Stage 2 (TTT+RL)':<28} | {a2_t1:<12} | {a2_t2:<12} | {a2_tm:<14} | {alt_200['top1_acc']:<10.4f} | {alt_200['top2_acc']:<10.4f}")
print(f"{'Step 200':<12} | {'Control Stage 2 (TTT-200)':<28} | {c2_t1:<12} | {c2_t2:<12} | {c2_tm:<14} | {ctrl_200['top1_acc']:<10.4f} | {ctrl_200['top2_acc']:<10.4f}")

print("-" * 115)
# Step 300
alt_300 = parse_report("test_reports/codet5_small_alternating_ttt_rl_20260725_3_ttt2_*.json")
ctrl_300 = parse_report("test_reports/codet5_small_ttt_only_control_20260725_ctrl_ttt300_*.json")
a3_t1 = f"{alt_300['top1_solved']}/{alt_300['attempted']}"
a3_t2 = f"{alt_300['top2_solved']}/{alt_300['attempted']}"
a3_tm = f"{alt_300['topmax_solved']}/{alt_300['attempted']}"
c3_t1 = f"{ctrl_300['top1_solved']}/{ctrl_300['attempted']}"
c3_t2 = f"{ctrl_300['top2_solved']}/{ctrl_300['attempted']}"
c3_tm = f"{ctrl_300['topmax_solved']}/{ctrl_300['attempted']}"

print(f"{'Step 300':<12} | {'Alternating Stage 3 (TTT+RL+TTT)':<28} | {a3_t1:<12} | {a3_t2:<12} | {a3_tm:<14} | {alt_300['top1_acc']:<10.4f} | {alt_300['top2_acc']:<10.4f}")
print(f"{'Step 300':<12} | {'Control Stage 3 (TTT-300)':<28} | {c3_t1:<12} | {c3_t2:<12} | {c3_tm:<14} | {ctrl_300['top1_acc']:<10.4f} | {ctrl_300['top2_acc']:<10.4f}")

print("-" * 115)
# Step 400
alt_400 = parse_report("test_reports/codet5_small_alternating_ttt_rl_20260725_4_rl2_*.json")
ctrl_400 = parse_report("test_reports/codet5_small_ttt_only_control_20260725_ctrl_ttt400_*.json")
a4_t1 = f"{alt_400['top1_solved']}/{alt_400['attempted']}"
a4_t2 = f"{alt_400['top2_solved']}/{alt_400['attempted']}"
a4_tm = f"{alt_400['topmax_solved']}/{alt_400['attempted']}"
c4_t1 = f"{ctrl_400['top1_solved']}/{ctrl_400['attempted']}"
c4_t2 = f"{ctrl_400['top2_solved']}/{ctrl_400['attempted']}"
c4_tm = f"{ctrl_400['topmax_solved']}/{ctrl_400['attempted']}"

print(f"{'Step 400':<12} | {'Alternating Stage 4 (TTT+RL+TTT+RL)':<28} | {a4_t1:<12} | {a4_t2:<12} | {a4_tm:<14} | {alt_400['top1_acc']:<10.4f} | {alt_400['top2_acc']:<10.4f}")
print(f"{'Step 400':<12} | {'Control Stage 4 (TTT-400)':<28} | {c4_t1:<12} | {c4_t2:<12} | {c4_tm:<14} | {ctrl_400['top1_acc']:<10.4f} | {ctrl_400['top2_acc']:<10.4f}")
print("=" * 115)

out = {
    "base": base,
    "step100": {"alternating": alt_100, "control": ctrl_100},
    "step200": {"alternating": alt_200, "control": ctrl_200},
    "step300": {"alternating": alt_300, "control": ctrl_300},
    "step400": {"alternating": alt_400, "control": ctrl_400},
}
Path("work/codet5_small_alternating_ttt_rl_20260725/side_by_side_comparison.json").write_text(json.dumps(out, indent=2))
