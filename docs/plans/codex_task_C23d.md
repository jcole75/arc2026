# C23d — add a 25%-pruned dev40 accuracy job (small follow-up to C23b/C23c), 2026-10-15

C23c (docs/experiments/task_c23c_20261015.md) found stock SGLang 0.5.21 serves Flash-Next with FP8 QSA KV, giving ~9–11
resident 59k contexts on 4×L4 at **25%** pruning (MTP0). So the 25% mask's ARC-2 accuracy is now the most important gate,
ahead of 50% and 37.5%.

Do: extend /home/ubuntu/arc2026-staged/memhole/c23b_20261015/c23_flashnext_job.sh (GH200, ssh ubuntu@192.222.56.189) and
its local source/tests/stage manifest with a `prune25` mode (own NAME/container/port, same 3.5 h wall, same hash/receipt
checks, consuming the 25% mask q33a derives), and install queue entry
/home/ubuntu/arc2026-staged/memhole/gh200_queue/queue/q33b0_flashnext_pruned25_dev40.sh (sorts after q33a_, before q33b_).
Keep everything else in the queue unchanged. Re-run the CPU tests, update docs/experiments/task_c23b_20261015.md with a short
C23d section, commit. Target ≤ 45 min. No GPU use unless the GPU is free (latest ARC-3 line not a claim), and then only a
≤ 15-min smoke of mask loading.

Rules: work in /home/jcole75/arc2026 (branch dev); commit your work with clear messages as you go; never spend money (no cloud instances, no paid APIs); never push Kaggle kernels or submit; never touch anything named arc3-* (containers, kernels, dirs) or the ARC-3 reservation lines in /home/ubuntu/GH200_SCHEDULE.md, except the read-only checkpoint/connector mounts already authorized in C23b; any GPU job on the GH200 must append a START/FINISH line to that schedule file, take flock /home/ubuntu/gh200_gpu.lock, and stop within 5 minutes if the latest ARC-3 line in that file is "ARC-3: CLAIMS GPU"; keep model weights and run outputs out of git; never copy Hugging Face or Kaggle tokens to remote machines; if blocked, write the question into the report and stop. Times in US Central.
