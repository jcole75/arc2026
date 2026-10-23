"""Job rules shared by the API and the dispatcher: names, paths, validation, cost.

Bucket layout:
  config/config.json, config/users.json          settings and API keys (sha256 only)
  uploads/<user>/<uid>/upload.json               an upload's record: files -> parts, bytes, sha256
  uploads/<user>/<uid>/parts/<rel>/<i:05d>       the uploaded bytes, in 24 MiB parts (the box joins them)
  jobs/<user>/<jid>/job.json, state.json         what was asked, and what has happened since
  jobs/<user>/<jid>/cancel.json                  a cancel request (the next check acts on it)
  jobs/<user>/<jid>/s0/a<n>/...                  attempt n: spec.json, working/ (= /kaggle/working), logs, DONE.json
  keys/<user>/<client_key>                       client_key -> job id
  queue/<stamp>_<user>_<jid>                     jobs not finished yet, oldest first
  ledger/<new-york-day>.json                     spend per user that day
"""
from __future__ import annotations

import datetime as dt
import re
import secrets

PART = 24 * 2**20
KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
USER_RE = re.compile(r"^[a-z][a-z0-9-]{1,20}$")
UPLOAD_RE = re.compile(r"^u[0-9]{14}[0-9a-f]{8}$")
JOB_RE = re.compile(r"^[0-9a-f]{16}$")
MOUNT_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
REL_CHARS = re.compile(r"^[A-Za-z0-9._@+=,() -]+$")
ENTRY_KINDS = (".ipynb", ".py", ".sh")
OPTIONS = ("machine", "prefer_us", "on_demand")   # submit options this service knows (old ones ignore what they don't)
MAX_FILES, MAX_UPLOAD_BYTES = 20000, 400 * 10**9
FINAL = ("done", "failed", "cancelled")

DEFAULT_CONFIG = {
    "paused": False,
    # On-demand boxes (a job's on_demand: true) are never preempted but cost 1.7-4x Spot: this many at once, all
    # users and box types together. More wait in the queue.
    "max_on_demand_vms": 1,
    "machines": {
        "l4x4": {
            "label": "4x L4 (g2-standard-48)",
            "machine_type": "g2-standard-48",
            # Built by image/build-startup.sh: Google's Deep Learning VM common-cu129-ubuntu-2204-nvidia-580-v20261019
            # (driver 580, so CUDA 13 containers run) plus docker and Kaggle's GPU image already pulled. A box runs
            # its job ~23 s after boot instead of ~8 min (smoke-002, 20-Oct).
            "image": "projects/cellensml/global/images/arc2-box-kaggle-v20261020",
            "container_image": "gcr.io/kaggle-gpu-images/python@sha256:"
                               "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
            "boot_disk_gb": 500,
            "max_vms": 8,
            # US first, then Canada; Europe/Asia only when those are out (the 30 GB image crosses an ocean).
            "zones": ["us-east4-a", "us-east4-c", "us-central1-a", "us-central1-b", "us-central1-c", "us-east1-b",
                      "us-east1-c", "us-east1-d", "us-west1-a", "us-west1-b", "us-west1-c", "us-west4-a",
                      "us-west4-c", "northamerica-northeast1-b", "northamerica-northeast1-c",
                      "northamerica-northeast2-a", "northamerica-northeast2-b"],
            "fallback_zones": ["europe-west4-a", "europe-west4-b", "europe-west4-c", "europe-west1-b",
                               "europe-west1-c", "asia-northeast3-a", "asia-northeast3-b"],
            # Spot g2-standard-48 per hour (20-Oct); Europe is an estimate.
            "price_per_vm_hour": {"default": 2.39, "us-east4": 2.13, "us-west4": 2.70,
                                  "northamerica-northeast1": 2.63, "northamerica-northeast2": 2.63, "europe-west4": 3.00, "europe-west1": 3.00,
                                  "asia-northeast3": 1.90},
            # On-demand g2-standard-48: Google's us-central1 list price (22-Oct); other regions run somewhat higher.
            "on_demand_price_per_vm_hour": {"default": 4.00},
            "zones_per_check": 4,
        },
        # NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM120), G4 series. G4 boots only from Hyperdisk Balanced (no
        # Persistent Disk) and runs on Titanium, so the NIC is gVNIC. Same box image (driver 580 covers Blackwell);
        # Kaggle's container may need a CUDA 12.8+ torch for SM120, which the job installs. Zones: Google's G4 list
        # (21-Oct). Spot prices are estimates (g4-standard-48 ~$0.9-2.3/h by region); correct them from billing.
        "rtx6000x1": {
            "label": "1x RTX PRO 6000 96 GB (g4-standard-48)",
            "machine_type": "g4-standard-48",
            "image": "projects/cellensml/global/images/arc2-box-kaggle-v20261020",
            "container_image": "gcr.io/kaggle-gpu-images/python@sha256:"
                               "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
            "boot_disk_gb": 500,
            "disk_type": "hyperdisk-balanced",
            "nic_type": "GVNIC",
            "max_vms": 4,
            "zones": ["us-central1-b", "us-central1-c", "us-central1-f", "us-east4-b", "us-east4-c", "us-east1-b",
                      "us-east1-d", "us-east5-a", "us-east5-b", "us-east5-c", "us-south1-a", "us-south1-b",
                      "us-west1-a", "us-west1-b", "us-west1-c", "us-west3-a", "us-west4-a", "us-west4-b",
                      "us-west4-c"],
            "fallback_zones": ["europe-west4-a", "europe-west4-b", "europe-west4-c", "europe-west1-b",
                               "europe-west1-c", "europe-north1-a", "europe-north1-b", "europe-north1-c"],
            "price_per_vm_hour": {"default": 1.20},
            "on_demand_price_per_vm_hour": {"default": 4.50},   # us-central1 list price (22-Oct)
            "zones_per_check": 4,
        },
        "rtx6000x4": {
            "label": "4x RTX PRO 6000 96 GB (g4-standard-192)",
            "machine_type": "g4-standard-192",
            "image": "projects/cellensml/global/images/arc2-box-kaggle-v20261020",
            "container_image": "gcr.io/kaggle-gpu-images/python@sha256:"
                               "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
            "boot_disk_gb": 1000,
            "disk_type": "hyperdisk-balanced",
            "nic_type": "GVNIC",
            "max_vms": 2,
            "zones": ["us-central1-b", "us-central1-c", "us-central1-f", "us-east4-b", "us-east4-c", "us-east1-b",
                      "us-east1-d", "us-east5-a", "us-east5-b", "us-east5-c", "us-south1-a", "us-south1-b",
                      "us-west1-a", "us-west1-b", "us-west1-c", "us-west3-a", "us-west4-a", "us-west4-b",
                      "us-west4-c"],
            "fallback_zones": ["europe-west4-a", "europe-west4-b", "europe-west4-c", "europe-west1-b",
                               "europe-west1-c", "europe-north1-a", "europe-north1-b", "europe-north1-c"],
            "price_per_vm_hour": {"default": 4.80},
            "on_demand_price_per_vm_hour": {"default": 18.00},   # 4x g4-standard-48's
            "zones_per_check": 4,
        },
    },
}


class BadRequest(ValueError):
    pass


def with_defaults(cfg: dict | None) -> dict:
    """The live config with settings that are newer than it filled in from DEFAULT_CONFIG: top-level keys, and keys
    of profiles it already has (it gains no profiles: `admin.py sync-machines` adds those). Live values win."""
    if not cfg:
        return DEFAULT_CONFIG
    out = DEFAULT_CONFIG | cfg
    out["machines"] = {name: DEFAULT_CONFIG["machines"].get(name, {}) | prof
                       for name, prof in (cfg.get("machines") or {}).items()}
    return out


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(s: str | None) -> dt.datetime | None:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc) if s else None


def ny_day(t: dt.datetime) -> str:
    from zoneinfo import ZoneInfo
    return t.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def new_job_id() -> str:
    return secrets.token_hex(8)


def new_upload_id(t: dt.datetime) -> str:
    return "u" + t.strftime("%Y%m%d%H%M%S") + secrets.token_hex(4)


def upload_root(user, uid):
    return f"uploads/{user}/{uid}"


def part_name(user, uid, rel, i):
    return f"{upload_root(user, uid)}/parts/{rel}/{i:05d}"


def job_root(user, jid):
    return f"jobs/{user}/{jid}"


def attempt_root(user, jid, n):
    return f"{job_root(user, jid)}/s0/a{n}"


def safe_rel(rel: str) -> bool:
    """A relative file path inside an upload or a job's outputs: no absolute paths, no '..', plain characters."""
    if not rel or len(rel) > 400 or rel.startswith("/") or "\\" in rel or "//" in rel:
        return False
    parts = rel.split("/")
    return all(p and p not in (".", "..") and REL_CHARS.match(p) for p in parts)


def region_of(zone: str) -> str:
    return zone.rsplit("-", 1)[0]


def is_us(zone: str) -> bool:
    return zone.startswith("us-")


def price(prof: dict, zone: str | None, on_demand: bool = False) -> float:
    p = prof["on_demand_price_per_vm_hour"] if on_demand else prof["price_per_vm_hour"]
    return float(p.get(region_of(zone), p["default"])) if zone else float(p["default"])


def flag(body: dict, name: str) -> bool:
    v = body.get(name, False)
    if v not in (True, False, None):
        raise BadRequest(f"{name}: true or false")
    return bool(v)


def normalize(user: str, body: dict, upload: dict | None, mounts: dict, cfg: dict) -> dict:
    """The request body -> the job record. `upload`/`mounts` are this user's ready upload records."""
    if body.get("kind", "box") != "box":
        raise BadRequest("only box jobs run here")
    key = body.get("client_key") or ""
    if not KEY_RE.match(key):
        raise BadRequest("client_key: 1-80 of A-Z a-z 0-9 . _ -, starting with a letter or digit")
    if not upload or upload.get("state") != "ready":
        raise BadRequest("upload_id: not one of your finished uploads")
    entry = body.get("entry") or ""
    if entry not in upload["files"] or not entry.endswith(ENTRY_KINDS):
        raise BadRequest(f"entry: a .ipynb, .py or .sh file in the upload (got {entry!r})")
    try:
        hours = float(body.get("hours", 12))
    except (TypeError, ValueError):
        raise BadRequest("hours: a number")
    if not 0.05 <= hours <= 24:
        raise BadRequest("hours: between 0.05 and 24")
    env = body.get("env") or {}
    if not isinstance(env, dict) or len(env) > 64:
        raise BadRequest("env: up to 64 NAME=value pairs")
    for k, v in env.items():
        if not ENV_RE.match(str(k)) or len(str(v)) > 4096:
            raise BadRequest(f"env: bad name or value too long: {k!r}")
    mounts_out = {}
    for name, rec in (mounts or {}).items():
        if not MOUNT_RE.match(name) or name == "job":
            raise BadRequest(f"mount name {name!r}: a-z 0-9 _ -, not 'job'")
        if not rec or rec.get("state") != "ready":
            raise BadRequest(f"mount {name!r}: not one of your finished uploads")
        mounts_out[name] = rec["id"]
    machine = body.get("machine", "l4x4")
    prof = (cfg.get("machines") or {}).get(machine)
    if not prof:
        raise BadRequest(f"machine: one of {sorted(cfg.get('machines') or {})}")
    prefer_us, on_demand = flag(body, "prefer_us"), flag(body, "on_demand")
    t = now()
    return {"id": new_job_id(), "user": user, "client_key": key, "kind": "box", "machine": machine,
            "upload_id": upload["id"], "entry": entry, "hours": hours, "network": bool(body.get("network")),
            "resume": bool(body.get("resume", True)), "env": {str(k): str(v) for k, v in env.items()},
            "mounts": mounts_out, "note": str(body.get("note") or "")[:300], "created_at": iso(t),
            "prefer_us": prefer_us, "on_demand": on_demand,
            "est_usd": round((hours + 0.25) * price(prof, None, on_demand), 2)}


def new_state(job: dict, t: dt.datetime) -> dict:
    return {"status": "queued", "cost_usd": 0.0, "updated_at": iso(t), "finished_at": None,
            "shards": [{"k": 0, "status": "pending", "attempts": [], "preemptions": 0, "failures": 0,
                        "never_up": 0, "zone_cursor": 0, "launch_errors": [], "waiting": None}]}


def attempt_cost(a: dict, prof: dict, t: dt.datetime, on_demand: bool = False) -> float:
    """Billed from when a check first saw the box up to when it ended (boxes that never came up cost nothing)."""
    start = parse(a.get("seen_at"))
    if not start:
        return 0.0
    end = parse(a.get("ended_at")) or t
    return max(0.0, (end - start).total_seconds()) / 3600 * price(prof, a.get("zone"), on_demand)


def job_status(state: dict) -> str:
    sh = state["shards"][0]
    if sh["status"] in FINAL:
        return sh["status"]
    return "running" if sh["status"] in ("launching", "running") else "queued"
