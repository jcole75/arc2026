import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B, O, A = "#2a78d6", "#eb6834", "#1baf7a"  # old keep192 line, from-33 (cap penalty), keep256
TXT, SUB, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
load = lambda f: {x["step"]: x for x in map(json.loads, open("/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/rlplot/" + f)) if x.strip() if True} if False else \
    {(x := json.loads(l))["step"]: x for l in open("/tmp/claude-1000/-home-jcole75-arc2026/4580f443-d735-47b2-a5e8-f63091c0bef7/scratchpad/rlplot/" + f) if l.strip()}
old, f33, k256 = load("fnrl_check_20261027_0750.jsonl"), load("fnrl_k192_from33_20261030.jsonl"), load("fnrl_k256_20261030.jsonl")
# holdout28, temperature 0.6, 4 seeds (step 18: 2 seeds); docs/experiments/fnx_sft_rl_20261025.md
h_old = {18: 8.0, 23: 11.0, 24: 10.25, 27: 11.75, 30: 7.25, 33: 12.25, 36: 11.0, 39: 10.25}
h_f33 = {33: 12.25, 36: 11.5}
K256_BASE = 12.5
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.titlecolor": TXT})
fig, axs = plt.subplots(3, 1, figsize=(9, 10.5), sharex=False, facecolor=SURF)
for ax in axs:
    ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=0.8); ax.spines[["top", "right"]].set_visible(False)

ax = axs[0]
ax.axhline(K256_BASE, color=SUB, lw=1.2, ls=(0, (4, 3)))
ax.text(17.6, K256_BASE + 0.15, "keep256, no RL: 12.5", color=SUB, fontsize=9, va="bottom")
for h, c, lab in ((h_old, B, "keep192 RL, old reward"), (h_f33, O, "keep192 RL from step 33, cap penalty")):
    xs = sorted(h); ax.plot(xs, [h[x] for x in xs], color=c, lw=2, marker="o", ms=7, mec=SURF, mew=2, label=lab)
ax.annotate("11.5", (36, 11.5), xytext=(6, 6), textcoords="offset points", color=TXT, fontsize=9)
ax.annotate("12.25", (33, 12.25), xytext=(-12, 8), textcoords="offset points", color=TXT, fontsize=9)
ax.annotate("10.25", (39, 10.25), xytext=(6, -12), textcoords="offset points", color=TXT, fontsize=9)
ax.set_title("Holdout: correct outputs per run (28 public-eval tasks the RL never trains on, 47 outputs, temp 0.6)", loc="left", fontsize=10.5)
ax.set_ylabel("correct per run"); ax.set_xlim(17, 41); ax.set_ylim(6, 13.5); ax.set_xlabel("RL step")
ax.legend(frameon=False, loc="lower left", fontsize=9)

for ax, key, scale, title, ylab in ((axs[1], "cap_rate", 100, "Training rollouts: share that ran out of room (64k cap)", "% capped"),
                                    (axs[2], "mean_len", 1e-3, "Training rollouts: mean reply length", "k tokens")):
    xs = [s for s in sorted(old) if s >= 18]
    ax.plot(xs, [old[s][key] * scale for s in xs], color=B, lw=2, marker="o", ms=5, mec=SURF, mew=1.5, label="keep192 RL, old reward")
    xs = [33] + [s for s in sorted(f33) if s >= 34]
    ax.plot(xs, [(old[33] if s == 33 else f33[s])[key] * scale for s in xs], color=O, lw=2, marker="o", ms=6, mec=SURF, mew=1.5,
            label="from step 33, cap penalty (rollouts 34 = still step-33 weights)")
    s1 = k256[1]
    ax.plot([41], [s1[key] * scale], color=A, marker="D", ms=7, mec=SURF, mew=1.5, ls="none", label="keep256 RL step 1 (new branch, plotted at right)")
    ax.set_title(title + "  (8 tasks × 8 samples per step: task mix moves these a lot)", loc="left", fontsize=10.5)
    ax.set_ylabel(ylab); ax.set_xlim(17, 42); ax.set_xlabel("RL step")
axs[1].legend(frameon=False, loc="upper left", fontsize=8.5)
fig.suptitle("keep192 RL, 10-30: old reward vs the cap-penalty restart from step 33", x=0.01, ha="left", fontsize=13, color=TXT, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig("/home/jcole75/arc2026/docs/experiments/rl_branches_20261030.png", dpi=130, facecolor=SURF)
print("ok")
