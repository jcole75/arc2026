# Operating Guidance & Competition Best Practices

This document outlines standard operating procedures for Kaggle competitions, covering quota management, validation strategy, submission hygiene, and team GPU box execution.

---

## 1. Compute & Quota Management

### Kaggle GPU Quota
* **Weekly Limit:** Kaggle provides approximately 30–60 hours of GPU quota per week per account. Quota resets every **Friday at 7:00 PM Central (00:00 UTC Saturday)**.
* **L4x4 Multi-GPU Cost:** Running an L4x4 session burns roughly **4 quota hours per clock hour**.
* **Budget Rule:** Limit visible non-scoring runs to at most 1–2 hours per day. Reserve official GPU runs for:
  1. Validating actual submission harness timing and memory footprint.
  2. Final official competition submissions.
* **Never Auto-Loop:** Never launch Kaggle kernel pushes in an automated unmonitored retry loop.

### Team GCP GPU Boxes (arc2-jobs)
* For large training runs, long sweeps, or unconstrained experiments, use the team GCP API (`run.py gcp submit`).
* **Hardware Profiles:**
  * `l4x4`: 4x NVIDIA L4 (23 GB VRAM each, 48 vCPUs, 192 GB RAM) - identical to Kaggle L4x4.
  * `rtx6000x1`: 1x RTX PRO 6000 Blackwell (96 GB VRAM, 48 vCPUs, 180 GB RAM).
  * `rtx6000x4`: 4x RTX PRO 6000 Blackwell (384 GB total VRAM, 192 vCPUs, 720 GB RAM).
* **Spot vs. On-Demand:**
  * Default to Spot for cost efficiency (~$2.39/hr for L4x4). Spot instances automatically resume from `/kaggle/working` checkpoints.
  * Use `--on-demand` only when runs cannot be restarted. Only one on-demand box runs at a time for the team.

---

## 2. Validation & Submission Hygiene

* **CV First:** Never submit an idea without establishing local Cross-Validation (CV).
* **CV vs. LB Correlation:** Record CV and Leaderboard (LB) scores for every single submission in [`docs/SUBMISSION_LEDGER.md`](SUBMISSION_LEDGER.md). If CV and LB diverge, investigate leakage or distribution shift.
* **Daily Submission Cap:** Competitions typically limit teams to 2 to 5 submissions per UTC day.
  * One official submission per UTC day is recommended until the final 1–2 weeks.
  * Never resubmit an errored submission without diagnosing the log (`run.py kernel watch` or `kaggle competitions submissions`).
* **Offline Execution Rule:** Competitions evaluate submissions in an offline sandbox.
  * Set `enable_internet: false` in `competition.yaml`.
  * Pre-package all external packages (wheels) and model weights into Kaggle datasets.

---

## 3. Daily Workflow Checklist

1. **Pull & Check:** Review recent git commits and team spend (`python run.py gcp me`).
2. **Experiment Locally or on GCP:**
   * Test code fast on CPU/local GPU.
   * Run heavy training/eval on GCP boxes: `python run.py gcp submit --notebook notebooks/baseline_submission.ipynb`.
3. **Stage Code to Kaggle:**
   * Package code to private Kaggle dataset: `python run.py dataset push -m "feat: updated feature extraction"`.
4. **Push & Validate Submission:**
   * Push kernel: `python run.py kernel push`.
   * Monitor execution: `python run.py kernel watch`.
5. **Log Entry:** Update [`docs/SUBMISSION_LEDGER.md`](SUBMISSION_LEDGER.md) with git SHA, CV score, and LB score.
