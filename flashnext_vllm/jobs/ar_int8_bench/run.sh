#!/usr/bin/env bash
# arc2-jobs box (Kaggle GPU image, 4x L4): INT8 vs bf16 all-reduce microbenchmark at the 27B decode shapes.
set -uo pipefail
nvidia-smi -L || true
nvidia-smi topo -m > /kaggle/working/topo.txt 2>&1 || true
python3 -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())" | tee /kaggle/working/torch.txt
for v in "" "NCCL_PROTO=Simple"; do
  echo "=== env: ${v:-default}" | tee -a /kaggle/working/run_bench.log
  env $v python3 -m torch.distributed.run --nproc_per_node 4 /kaggle/input/job/ar_bench.py 2>&1 | tee -a /kaggle/working/run_bench.log
  [ -f /kaggle/working/ar_bench.json ] && mv /kaggle/working/ar_bench.json "/kaggle/working/ar_bench_${v:-default}.json"
done
echo "ar_bench exit $(date -u +%FT%TZ)"
