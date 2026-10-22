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


def _geo():
    """Country/region of the box's egress IP (GCE IPs geolocate to their region); used when metadata is unreachable."""
    for url, keys in (("https://ipinfo.io/json", ("country", "region")), ("http://ip-api.com/json/", ("countryCode", "regionName"))):
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                j = json.loads(r.read().decode())
            return {"country": j.get(keys[0]), "region": j.get(keys[1])}
        except Exception:  # noqa: BLE001
            continue
    return {"country": None, "region": None}


def probe():
    """Zone + service-account identity of this VM; falls back to IP geolocation (fnxacc-024: the arc2-jobs container
    cannot reach the GCE metadata server, so zone and VM identity are unavailable there)."""
    zone = (_meta("instance/zone") or "").rsplit("/", 1)[-1]
    email = _meta("instance/service-accounts/default/email")
    scopes = (_meta("instance/service-accounts/default/scopes") or "").split()
    info = {"zone": zone, "sa_email": email, "scopes": scopes[:6]}
    if not zone:
        info.update(_geo())
    return info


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


COUNTRIES = tuple(c.strip() for c in os.environ.get("FNX_GCS_COUNTRIES", "US,CA").split(",") if c.strip())


def zone_ok(info):
    """True when fetching is free or near-free: a US/Canadian GCE zone, or (no metadata) an egress IP in US/CA."""
    if "*" in ZONES:
        return True
    zone = info.get("zone") or ""
    if zone:
        return any(zone.startswith(z) for z in ZONES)
    return (info.get("country") or "") in COUNTRIES


def fetch(name, dest: Path, event=print, workers=16):
    """Download gs://BUCKET/fnx/<name>/ into dest. Returns True iff the manifest and every file check out."""
    if not BUCKET:
        return False
    info = probe()
    if not zone_ok(info):
        event("gcs_skip", reason="zone", **info)
        return False
    t = time.time()
    signed = _signed_urls(name)
    if signed and not os.environ.get("FNX_GCS_TOKEN"):
        return _fetch_signed(name, dest, signed, info, event, workers, t)
    if not os.environ.get("FNX_GCS_TOKEN") and not _meta("instance/service-accounts/default/email"):
        # no signed URLs for this name, no token and no VM identity: nothing can authenticate (fnxacc-031 hit the
        # metadata-server error here); report a miss instead of letting google-auth probe GCE metadata
        event("gcs_skip", reason="no_credentials_for_" + name, **info)
        return False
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


# ---------------------------------------------------------------- signed-URL path (no credentials on the box)
SIGNED_FILE = os.environ.get("FNX_GCS_SIGNED", str(Path(os.environ.get("JOB_DIR", "/kaggle/input/job")) / "gcs_signed_urls.json"))


def _signed_urls(name):
    """{relative path: signed GET url} for one cached dir, from the job bundle (sign_manifest.py writes it)."""
    try:
        data = json.loads(Path(SIGNED_FILE).read_text())
    except Exception:  # noqa: BLE001
        return None
    entry = data.get(name)
    if not entry or time.time() > float(entry.get("expires", 0)):
        return None
    return entry


def _download_url(url, path: Path, size: int, retries=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            if path.exists() and path.stat().st_size == size:
                return None
            with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as fh:
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if path.stat().st_size == size:
                return None
            err = f"size {path.stat().st_size} != {size}"
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
        time.sleep(2 * (attempt + 1))
    return err


def _fetch_signed(name, dest: Path, entry, info, event, workers, t):
    from concurrent.futures import ThreadPoolExecutor
    manifest, urls = entry["manifest"], entry["urls"]
    dest.mkdir(parents=True, exist_ok=True)
    todo = [rel for rel, size in manifest.items()
            if not ((dest / rel).exists() and (dest / rel).stat().st_size == size)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        errs = list(ex.map(lambda rel: (rel, _download_url(urls[rel], dest / rel, manifest[rel])), todo))
    bad = [(rel, e) for rel, e in errs if e]
    gb = round(sum(manifest.values()) / 1e9, 1)
    if bad:
        event("gcs_fetch_failed", name=name, mode="signed", failed=len(bad), first=f"{bad[0][0]}: {bad[0][1]}"[:300],
              seconds=round(time.time() - t))
        return False
    event("gcs_fetch", name=name, mode="signed", ok=True, files=len(manifest), fetched=len(todo), gb=gb,
          seconds=round(time.time() - t), **info)
    return True
