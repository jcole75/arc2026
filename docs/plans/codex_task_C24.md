# C24 — Flash-Next on Kaggle 4×L4 via stock SGLang: speed-canary notebook + NVIDIA FP4-Local feasibility (2026-10-16)

Why: Flash-Next solved 83 and 76 of 172 eval120 outputs (two seeds) vs the 27B's 64 and 63 on the same harness, with about
the same tokens per output. It beats the 27B on Kaggle if it sustains roughly ≥ 0.7–0.8× the 27B's L4 throughput
(27B ≈ 370–450 tok/s), i.e. **≥ ~300 tok/s sustained at depth on 4×L4**. vLLM 0.30 cannot get there (QSA forces BF16 KV;
C23). C23c (docs/experiments/task_c23c_20261015.md) found stock SGLang 0.5.21 implements Flash-Next with FP8 e4m3 QSA KV
and estimated 9–11 resident 59k contexts at 25% pruning (MTP0). The user approved building this (10-16).

Read first: task_c23c_20261015.md (SGLang source trace, FA4→FA2 trap on SM89, TP4 FR-Spec bug, budget script
scripts/c23c_flashnext_budget.py), task_c23_20261015.md and task_c23b_20261015.md (masks, budgets, notebook
notebooks/arc2026-flashnext-l4-speed-canary-20261015.ipynb built for vLLM), task_c15_20261013.md (public Kaggle
attachments: keithtyser RadixArk NVFP4 model, richardcsaky overlay; prune12 mask at configs/flashnext/prune12_csaky_20260928.json),
task_c21_20261014.md (how SGLang 0.5.21 was installed on L4 for the 27B), and the NVIDIA model card
https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local (QAD-trained NVFP4 experts, MXFP8 attention projections, FP8 KV,
~96 GiB on disk; served only via Blackwell b12x vLLM containers; upstream vLLM lacks its scale format).

Do:
1. **Kaggle SGLang canary notebook (build only; I push it).** Self-contained notebook (all code inline; datasets only for
   weights/wheels): stock SGLang 0.5.21 offline wheelhouse for Kaggle's image (CUDA/driver of the L4 image; include a
   working SM89 FA2 path and prove QSA resolves to it), TP4(+EP if supported), MTP0, vision dropped, host PLE, FP8 e4m3
   KV, expert pruning applied at load (prune12 first — the only mask we have — with the code path parameterised for a
   25% mask later). Weights: prefer public Kaggle attachments already identified (RadixArk NVFP4 via keithtyser);
   check whether an Intel AutoRound INT4 / albucino Flash-Next copy exists as a public Kaggle model/dataset (read-only
   search; ARC-3's own datasets on this account may be listed but not modified — report them, I'll decide).
   Workload: dev-style direct prompts from the visible placeholder tasks (training tasks), xhigh, offered 4/8/12 streams
   ~20 min each; log aggregate and 5-min tok/s, per-stream tok/s, resident requests, preemptions/retractions, KV usage,
   load time; write a valid placeholder submission.json. ≤ 80 min total incl. load. Save as
   notebooks/arc2026-flashnext-sglang-l4-canary-20261016.ipynb + kernel-metadata (private, L4 machine shape, no internet);
   report which datasets must exist and, if we must upload any (wheelhouse), prepare the dataset dir under
   /media/jcole75/8T/arc2026-data with dataset-metadata.json but do not upload — tell me size and contents.
2. **NVIDIA Qwen3.8-Flash-Next-FP4-Local on SM89 (desk/source only; no weight download beyond config/index/
   quant-config JSONs).** Can stock SGLang 0.5.21 (or vLLM 0.30) load its modelopt_mixed scale format? Can its NVFP4
   experts run via Marlin W4A16 and its MXFP8 attention projections via any SM89 path (W8A16 / dequant-at-load), and
   what is the per-rank memory vs the RadixArk NVFP4 base (budget rows like C23c)? Any public accuracy evidence that QAD
   experts beat PTQ NVFP4? Effort estimate for a loader shim. Verdict: worth a GH200 accuracy test and/or an L4 variant?
3. Report docs/experiments/task_c24_20261016.md with every number/command, the notebook path, datasets needed, and the
   go rule: **promote Flash-Next only if the L4 canary's per-stream rate × the budget's resident streams ≥ ~300 tok/s
   AND pruned dev40 accuracy holds (q40 prune12 job running on the GH200 now; reference unpruned 23/40, 21/40).**
   Commit as you go. Target ~4 h.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; write a dated report to docs/experiments/<task>_<date>.md with every number and command; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels, upload datasets, or submit; never touch anything named arc3-* (containers, kernels, dirs, datasets — reading their public metadata is fine) or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md on the GH200 (ssh ubuntu@192.222.56.189); no GPU jobs in this task (the GH200 is running q40); keep model weights and run outputs out of git (use /media/jcole75/8T/arc2026-runs and /media/jcole75/8T/arc2026-data locally; check `df -h /` and stop if root free space would drop below ~200 GB); never copy Hugging Face or Kaggle tokens to remote machines; if blocked or uncertain about a decision that costs more than ~1 GPU-hour, write the question into the report and stop. Times in US Central.
