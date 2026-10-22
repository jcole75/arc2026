"""Model-directory cache in Jack's GCS bucket, for arc2-jobs boxes (Spot VMs that lose /tmp on every preemption).

Each box attempt otherwise re-downloads the 125 GB hybrid (7-8 min), prunes (1.6 min) and requantizes (0.5 min) before
it can boot. With the finished model directory in gs://<bucket>/fnx/<name>/ a US box fetches it in 1-3 min instead.

Env:
  FNX_GCS_BUCKET   bucket name (unset = module inert)
  FNX_GCS_TOKEN    OAuth2 access token for a bucket-scoped service account (optional; 1 h). Without it the VM's own
                   GCE identity is used (works once that service account has objectViewer on the bucket).
  FNX_GCS_ZONES    comma list of zone prefixes allowed to fetch (default "us-,northamerica-": free or ~1 c/GB egress;
                   a European box pays ~8 c/GB, so it falls back to the HF download)
  FNX_GCS_PUSH     "1": after the model directory exists, upload it (seed run)
Design: one JSON manifest per cached dir (relative path -> size); fetch verifies every file's size and the receipt
files, so a half-written cache is treated as absent.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

MANIFEST = "GCS_MANIFEST.json"
BUCKET = os.environ.get("FNX_GCS_BUCKET", "")
ZONES = tuple(z.strip() for z in os.environ.get("FNX_GCS_ZONES", "us-,northamerica-").split(",") if z.strip())
_META = "http://metadata.google.internal/computeMetadata/v1/"


def _meta(path, timeout=2):
    try:
        req = urllib.request.Request(_META + path, headers={"Metadata-Flavor": "Google"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()
    except Exception:  # noqa: BLE001  (not on GCE, or metadata blocked)
        return None


def probe():
    """Zone + service-account identity of this VM (so the bucket can be opened to it without any token)."""
    zone = (_meta("instance/zone") or "").rsplit("/", 1)[-1]
    email = _meta("instance/service-accounts/default/email")
    scopes = (_meta("instance/service-accounts/default/scopes") or "").split()
    return {"zone": zone, "sa_email": email, "scopes": scopes[:6]}


def _ensure_lib():
    try:
        import google.cloud.storage  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess, sys
    for extra in ([], ["--break-system-packages"]):
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", *extra, "google-cloud-storage"],
                          capture_output=True).returncode == 0:
            break


def _client():
    _ensure_lib()
    from google.cloud import storage
    tok = os.environ.get("FNX_GCS_TOKEN")
    if tok:
        from google.oauth2.credentials import Credentials
        return storage.Client(project="arc-challenge-research-409722", credentials=Credentials(tok))
    return storage.Client(project="arc-challenge-research-409722")


def zone_ok(zone):
    return "*" in ZONES or (bool(zone) and any(zone.startswith(z) for z in ZONES))


def fetch(name, dest: Path, event=print, workers=16):
    """Download gs://BUCKET/fnx/<name>/ into dest. Returns True iff the manifest and every file check out."""
    if not BUCKET:
        return False
    info = probe()
    if not zone_ok(info["zone"]):
        event("gcs_skip", reason="zone", **info)
        return False
    t = time.time()
    try:
        from google.cloud.storage import transfer_manager
        bucket = _client().bucket(BUCKET)
        prefix = f"fnx/{name}/"
        mb = bucket.blob(prefix + MANIFEST)
        if not mb.exists():
            event("gcs_miss", name=name, **info)
            return False
        manifest = json.loads(mb.download_as_text())
        dest.mkdir(parents=True, exist_ok=True)
        todo = [rel for rel, size in manifest.items()
                if not ((dest / rel).exists() and (dest / rel).stat().st_size == size)]
        if todo:
            # blob_names are relative to blob_name_prefix; each lands at dest/<relative name>
            results = transfer_manager.download_many_to_path(
                bucket, todo, destination_directory=str(dest), blob_name_prefix=prefix,
                max_workers=workers, worker_type=transfer_manager.THREAD, create_directories=True, raise_exception=False)
            bad = [(rel, r) for rel, r in zip(todo, results) if isinstance(r, Exception)]
            if bad:
                event("gcs_fetch_failed", name=name, failed=len(bad), first=f"{bad[0][0]}: {bad[0][1]!s}"[:300])
                return False
        wrong = [rel for rel, size in manifest.items()
                 if not (dest / rel).exists() or (dest / rel).stat().st_size != size]
        gb = round(sum(manifest.values()) / 1e9, 1)
        event("gcs_fetch", name=name, ok=not wrong, files=len(manifest), fetched=len(todo), gb=gb,
              seconds=round(time.time() - t), **info)
        return not wrong
    except Exception as e:  # noqa: BLE001
        event("gcs_fetch_error", name=name, error=str(e)[:300], seconds=round(time.time() - t))
        return False


def push(name, src: Path, event=print, workers=16):
    """Upload src/ to gs://BUCKET/fnx/<name>/ and write the manifest last (so readers never see a partial cache)."""
    if not BUCKET or not src.is_dir():
        return False
    t = time.time()
    try:
        from google.cloud.storage import transfer_manager
        bucket = _client().bucket(BUCKET)
        prefix = f"fnx/{name}/"
        files = sorted(p for p in src.rglob("*") if p.is_file() and p.name != MANIFEST)
        rels = [str(p.relative_to(src)) for p in files]
        results = transfer_manager.upload_many_from_filenames(
            bucket, rels, source_directory=str(src), blob_name_prefix=prefix, max_workers=workers,
            worker_type=transfer_manager.THREAD, raise_exception=False, skip_if_exists=True)
        bad = [(rel, r) for rel, r in zip(rels, results) if isinstance(r, Exception)]
        if bad:
            event("gcs_push_failed", name=name, failed=len(bad), first=f"{bad[0][0]}: {bad[0][1]!s}"[:300])
            return False
        manifest = {rel: p.stat().st_size for rel, p in zip(rels, files)}
        bucket.blob(prefix + MANIFEST).upload_from_string(json.dumps(manifest, indent=1), content_type="application/json")
        event("gcs_push", name=name, files=len(files), gb=round(sum(manifest.values()) / 1e9, 1),
              seconds=round(time.time() - t))
        return True
    except Exception as e:  # noqa: BLE001
        event("gcs_push_error", name=name, error=str(e)[:300], seconds=round(time.time() - t))
        return False
