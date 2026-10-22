"""Write gcs_signed_urls.json for the box jobs: 12-hour signed GET URLs for every file of the cached model dirs.

Usage: python3 sign_manifest.py OUT.json NAME [NAME ...]   (run where gcloud is logged in as Jack)
The box then fetches the model with plain HTTPS: no bucket token travels with the job, and a preempted job that
restarts within the job's 5-hour life still finds its files (a 1-hour FNX_GCS_TOKEN would have expired).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

BUCKET = "arc2026-fnx-cache"
SA = "fnx-cache-rw@arc-challenge-research-409722.iam.gserviceaccount.com"
DURATION = "12h"  # gcloud caps impersonated (key-less) signing at 12 h; a box job runs <= 5 h incl. restarts


def sign(name):
    prefix = f"gs://{BUCKET}/fnx/{name}/"
    manifest = json.loads(subprocess.run(["gcloud", "storage", "cat", prefix + "GCS_MANIFEST.json"],
                                         capture_output=True, text=True, check=True).stdout)
    out = subprocess.run(["gcloud", "storage", "sign-url", f"--impersonate-service-account={SA}", f"--duration={DURATION}", "--region=us",
                          "--format=json", *(prefix + rel for rel in manifest)], capture_output=True, text=True, check=True).stdout
    urls = {}
    for row in json.loads(out):
        rel = row["resource"].split(f"/fnx/{name}/", 1)[1]
        urls[rel] = row["signed_url"]
    missing = [rel for rel in manifest if rel not in urls]
    if missing:
        raise SystemExit(f"{name}: no signed url for {missing[:3]}")
    return {"manifest": manifest, "urls": urls, "expires": time.time() + 12 * 3600 - 600, "signed_at": time.time()}


def main():
    out, names = Path(sys.argv[1]), sys.argv[2:]
    data = {n: sign(n) for n in names}
    out.write_text(json.dumps(data))
    print(out, {n: len(v["urls"]) for n, v in data.items()}, f"{out.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
