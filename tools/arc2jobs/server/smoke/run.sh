#!/bin/bash
# arc2-jobs smoke test: GPUs, topology, the read-only input, outputs, and (with --network) that the internet works
# while the box's credentials and private networks stay unreachable.
set -u
echo "== gpus"; nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "== topology"; nvidia-smi topo -m
echo "== p2p"; python3 -c "import torch; n=torch.cuda.device_count(); print(n, 'gpus', torch.version.cuda, [[torch.cuda.can_device_access_peer(i,j) for j in range(n)] for i in range(n)])"
echo "== input is read-only"; touch /kaggle/input/job/x 2>/dev/null && echo "WRITABLE (bad)" || echo "read-only (good)"
echo "== disk, shm"; df -h /kaggle/working /dev/shm | tail -2
echo "== metadata server (must fail)"; curl -s -m 5 -H 'Metadata-Flavor: Google' http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token && echo "REACHABLE (bad)" || echo "blocked (good)"
echo "== private range (must fail)"; curl -s -m 5 http://10.128.0.1/ > /dev/null && echo "REACHABLE (bad)" || echo "blocked (good)"
echo "== internet"; curl -s -o /dev/null -m 10 -w "pypi %{http_code}\n" https://pypi.org/simple/ || echo "no internet"
mkdir -p /kaggle/working/out && date -u > /kaggle/working/out/hello.txt && head -c 50000000 /dev/urandom > /kaggle/working/out/50mb.bin
echo "== done"
