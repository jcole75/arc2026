# Runs ON Keith's B300 (Jack 31-Oct: egress the RL checkpoints to the GCP bucket; the node uploads at ~70 MB/s vs ~0.9 MB/s to the
# office machine). Every 120 s it uploads new or changed run files to gs://arc2026-fnx-cache/b300_async_20261101/ with the 1-h
# service-account token in /mnt/nvme/.gcs_token (refreshed from the office machine by scripts/b300_gcs_token.sh):
# every rank-0 adapter_stepK (adapter + json), every rank's groups.jsonl, the newest optimizer.pt, rl_log/LINE_ENV/BASE_STEP of
# every rank, kit/gen logs, the queue's weights/latest.json and cooldown files. Enough to resume training anywhere.
import json
import time
import urllib.request
from pathlib import Path

W = Path("/mnt/nvme/gb300_kit/work")
PFX = "b300_async_20261101"
DONE = Path("/mnt/nvme/gcs_done.json")
done = json.loads(DONE.read_text()) if DONE.exists() else {}


def put(p, key):
    tok = open("/mnt/nvme/.gcs_token").read().strip()
    req = urllib.request.Request(f"https://storage.googleapis.com/arc2026-fnx-cache/{PFX}/{key}", data=open(p, "rb").read(),
                                 method="PUT", headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/octet-stream"})
    urllib.request.urlopen(req, timeout=600).read()


while True:
    files = []
    for r in sorted(W.glob("runs/D*/rl")):
        for d in r.glob("adapter_step*"):
            files += [d / "groups.jsonl"] + ([d / "adapter.safetensors", d / "adapter.json"] if r.parent.name == "D0" else [])
        files += [r / n for n in ("rl_log.jsonl", "LINE_ENV", "BASE_STEP")]
    steps = sorted(W.glob("runs/D0/rl/adapter_step*"), key=lambda d: int(d.name[12:]))
    if steps:
        files.append(steps[-1] / "optimizer.pt")
    files += list(W.glob("runs/*/kit.txt")) + list(W.glob("runs/*/gen.log")) + [W / "runs/run_async.txt", W / "queue/weights/latest.json"]
    files += list(W.glob("queue/cooldown*.json"))
    n = 0
    for p in files:
        if not p.is_file():
            continue
        st = p.stat()
        sig = f"{st.st_size}:{int(st.st_mtime)}"
        key = str(p.relative_to(W))
        if done.get(key) == sig or time.time() - st.st_mtime < 20:   # unchanged, or possibly still being written
            continue
        try:
            put(p, key)
            done[key] = sig
            n += 1
        except Exception as e:  # noqa: BLE001
            print(time.strftime("%H:%M:%S"), "FAIL", key, str(e)[:120], flush=True)
    DONE.write_text(json.dumps(done))
    print(time.strftime("%H:%M:%S"), "uploaded", n, "files; newest step", steps[-1].name if steps else None, flush=True)
    time.sleep(120)
