"""arc2-jobs admin, run on Son's PC with his gcloud login. Reads and writes only config/ in gs://cellensml-arc2-jobs.

  python admin.py init                                   default config + empty users (keeps what exists)
  python admin.py add-user jack --cap 100 --max-vms 4     new key -> D:\\codex-work\\arc2-jobs-keys\\jack.key (never printed)
  python admin.py set-user jack [--cap N] [--max-vms N] [--disable | --enable] [--pause | --unpause]
  python admin.py new-key jack                           replace a user's key (the old one stops working)
  python admin.py machine [--name l4x4] [--max-vms N] [--image URI]   show or change one box profile's cap or VM image
  python admin.py sync-machines                          add box profiles that are new in jobs.DEFAULT_CONFIG (keeps the rest)
  python admin.py on-demand [--max N]                    show or change how many on-demand boxes may run at once (all users)
  python admin.py pause | resume                         stop or restart all launches
  python admin.py show                                   config and users (no key hashes)
  python admin.py status                                 the last dispatcher check and the queue
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "service"))
import jobs as J  # noqa: E402

BUCKET = "gs://cellensml-arc2-jobs"
PROJECT = "cellensml"
KEYS = Path(os.environ.get("ARC2JOBS_KEYS_DIR", r"D:\codex-work\arc2-jobs-keys"))
GCLOUD = [os.environ.get("CLOUDSDK_PYTHON", r"C:\python312\python.exe"),
          os.path.expandvars(r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\lib\gcloud.py")]


def gcloud(*args, data=None):
    env = dict(os.environ, CLOUDSDK_PYTHON=GCLOUD[0])
    p = subprocess.run(GCLOUD + list(args), input=data, capture_output=True, env=env)
    if p.returncode:
        raise SystemExit(f"gcloud {' '.join(args[:3])}: {p.stderr.decode(errors='replace')[-600:]}")
    return p.stdout


def read(name, default=None):
    try:
        return json.loads(gcloud("storage", "cat", f"{BUCKET}/{name}"))
    except SystemExit as exc:
        msg = str(exc).lower()
        if "matched no objects" in msg or "no urls matched" in msg or "not found" in msg:
            return default
        raise


def write(name, obj):
    gcloud("storage", "cp", "-", f"{BUCKET}/{name}", "--content-type=application/json",
           data=json.dumps(obj, indent=1, sort_keys=True).encode())


def box_sa(user):
    return f"arc2-box-{user}@{PROJECT}.iam.gserviceaccount.com"


def new_key(user):
    KEYS.mkdir(parents=True, exist_ok=True)
    key = "arc2_" + secrets.token_urlsafe(32)
    (KEYS / f"{user}.key").write_text(key + "\n")
    return hashlib.sha256(key.encode()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    p = sub.add_parser("add-user")
    p.add_argument("user")
    p.add_argument("--cap", type=float, default=100)
    p.add_argument("--max-vms", type=int, default=4)
    p = sub.add_parser("set-user")
    p.add_argument("user")
    p.add_argument("--cap", type=float)
    p.add_argument("--max-vms", type=int)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--disable", action="store_true")
    g.add_argument("--enable", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--pause", action="store_true")
    g.add_argument("--unpause", action="store_true")
    sub.add_parser("new-key").add_argument("user")
    p = sub.add_parser("machine")
    p.add_argument("--name", default="l4x4")
    p.add_argument("--max-vms", type=int)
    p.add_argument("--image", help="projects/<p>/global/images/<name>")
    sub.add_parser("on-demand").add_argument("--max", type=int, help="on-demand boxes at once, all users together")
    for name in ("pause", "resume", "show", "status", "sync-machines"):
        sub.add_parser(name)
    a = ap.parse_args(argv)

    if a.cmd == "init":
        if read("config/config.json") is None:
            write("config/config.json", J.DEFAULT_CONFIG)
            print("wrote config/config.json")
        if read("config/users.json") is None:
            write("config/users.json", {})
            print("wrote config/users.json")
        return
    if a.cmd in ("add-user", "set-user", "new-key"):
        users = read("config/users.json", {})
        if a.cmd == "add-user":
            if not J.USER_RE.match(a.user) or a.user in users:
                raise SystemExit("user: 2-21 of a-z 0-9 -, starting with a letter, and new")
            users[a.user] = {"key_sha256": new_key(a.user), "daily_cap_usd": a.cap, "max_vms": a.max_vms,
                             "sa": box_sa(a.user)}
            print(f"added {a.user}: key in {KEYS / (a.user + '.key')} (deliver it privately); box account "
                  f"{box_sa(a.user)} must exist with its grants before their jobs launch")
        elif a.user not in users:
            raise SystemExit(f"no user {a.user}")
        elif a.cmd == "new-key":
            users[a.user]["key_sha256"] = new_key(a.user)
            print(f"new key for {a.user} in {KEYS / (a.user + '.key')}")
        else:
            rec = users[a.user]
            if a.cap is not None:
                rec["daily_cap_usd"] = a.cap
            if a.max_vms is not None:
                rec["max_vms"] = a.max_vms
            if a.disable or a.enable:
                rec["disabled"] = bool(a.disable)
            if a.pause or a.unpause:
                rec["paused"] = bool(a.pause)
        write("config/users.json", users)
        return
    cfg = read("config/config.json", J.DEFAULT_CONFIG)
    if a.cmd in ("pause", "resume"):
        cfg["paused"] = a.cmd == "pause"
        write("config/config.json", cfg)
    elif a.cmd == "sync-machines":
        new = {k: v for k, v in J.DEFAULT_CONFIG["machines"].items() if k not in cfg["machines"]}
        cfg["machines"].update(new)
        if new:
            write("config/config.json", cfg)
        print(f"added {sorted(new) or 'nothing'}; profiles now {sorted(cfg['machines'])}")
    elif a.cmd == "on-demand":
        if a.max is not None:
            if a.max < 0:
                raise SystemExit("--max: 0 or more (0 turns on-demand boxes off)")
            cfg["max_on_demand_vms"] = a.max
            write("config/config.json", cfg)
        print(f"max_on_demand_vms: {J.with_defaults(cfg)['max_on_demand_vms']} (all users and box types together)")
    elif a.cmd == "machine":
        if a.name not in cfg["machines"]:
            raise SystemExit(f"no profile {a.name}: one of {sorted(cfg['machines'])}")
        prof = cfg["machines"][a.name]
        if a.max_vms is not None:
            prof["max_vms"] = a.max_vms
        if a.image:
            prof["image"] = a.image
        if a.max_vms is not None or a.image:
            write("config/config.json", cfg)
        print(json.dumps({k: v for k, v in prof.items() if k != "zones"}, indent=1))
    elif a.cmd == "show":
        users = read("config/users.json", {})
        print(json.dumps({"paused": cfg.get("paused"), "l4x4_max_vms": cfg["machines"]["l4x4"]["max_vms"],
                          "max_on_demand_vms": J.with_defaults(cfg)["max_on_demand_vms"],
                          "users": {u: {k: v for k, v in r.items() if k != "key_sha256"} for u, r in users.items()}},
                         indent=1))
    elif a.cmd == "status":
        print(json.dumps(read("status/last-check.json", {}), indent=1))
        try:
            print(gcloud("storage", "ls", f"{BUCKET}/queue/").decode(errors="replace"))
        except SystemExit:
            print("(queue empty)")


if __name__ == "__main__":
    main()
