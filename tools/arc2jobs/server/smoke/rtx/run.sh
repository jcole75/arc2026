#!/usr/bin/env bash
# RTX PRO 6000 (G4) smoke box: the GPU as the host and the Kaggle container see it, then whether torch runs on
# Blackwell (SM120) - the image's own torch first, then a CUDA 12.8 torch if the image's can't. Results in
# /kaggle/working/rtx_smoke.json.  Submit: boxjobs.py submit-box --machine rtx6000x1 --dir smoke/rtx --entry run.sh --network --hours 0.75
set -uo pipefail
W=/kaggle/working
echo "rtx smoke start $(date -u +%FT%TZ)"
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv | tee $W/gpu.csv
cat > /tmp/check.py <<'PY'
import json, sys, time
r = {"python": sys.version.split()[0]}
try:
    import torch
    r.update(torch=torch.__version__, cuda=torch.version.cuda, available=torch.cuda.is_available())
    r["arch_list"] = torch.cuda.get_arch_list()
    r["name"], r["capability"] = torch.cuda.get_device_name(0), list(torch.cuda.get_device_capability(0))
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    (a @ a).sum().item()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20):
        c = a @ a
    torch.cuda.synchronize()
    r["bf16_matmul_tflops"] = round(20 * 2 * 8192**3 / (time.time() - t) / 1e12, 1)
    r["matmul_ok"] = bool(torch.isfinite(c).all().item())
except Exception as exc:  # noqa: BLE001
    r["error"] = repr(exc)[:600]
print(json.dumps(r))
PY
python3 /tmp/check.py | tee $W/torch_image.json
if ! grep -q '"matmul_ok": true' $W/torch_image.json; then
  echo "image torch can't run here; trying a CUDA 12.8 torch"
  python3 -m pip install -q --target /tmp/t128 torch --index-url https://download.pytorch.org/whl/cu128 > $W/pip_cu128.log 2>&1
  PYTHONPATH=/tmp/t128 python3 /tmp/check.py | tee $W/torch_cu128.json
fi
python3 - <<'PY'
import json, pathlib
w = pathlib.Path("/kaggle/working")
out = {p.stem: json.loads(p.read_text()) for p in sorted(w.glob("torch_*.json"))}
out["gpu_csv"] = (w / "gpu.csv").read_text()
(w / "rtx_smoke.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
PY
echo "rtx smoke end $(date -u +%FT%TZ)"
