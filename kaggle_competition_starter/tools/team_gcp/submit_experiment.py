#!/usr/bin/env python3
"""Submit an experiment or notebook to the team GCP GPU box (4x L4 or RTX 6000).

Usage:
    python tools/team_gcp/submit_experiment.py --client-key exp001 --dir ./experiments/exp001 --entry run.py
    python tools/team_gcp/submit_experiment.py --client-key baseline-01 --notebook notebooks/baseline_submission.ipynb
    python tools/team_gcp/submit_experiment.py --status exp001
    python tools/team_gcp/submit_experiment.py --download exp001 --out ./results/exp001
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from tools.team_gcp.boxjobs import Client, summary


def get_client() -> Client:
    cfg = get_config()
    return Client(url=cfg.gcp_api_url)


def submit_notebook_job(
    client_key: str,
    notebook_path: Path,
    hours: float,
    machine: str,
    on_demand: bool,
    prefer_us: bool,
    network: bool = False,
    mounts: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
) -> str:
    """Package a notebook along with src/ and tools/ and launch it as a box job."""
    c = get_client()
    with tempfile.TemporaryDirectory(prefix="gcp-box-stage-") as tmpdir:
        staging_dir = Path(tmpdir)
        # Copy notebook into staging
        shutil.copy2(notebook_path, staging_dir / notebook_path.name)
        # Copy src and tools if present
        for d in ("src", "tools"):
            if (PROJECT_ROOT / d).exists():
                shutil.copytree(PROJECT_ROOT / d, staging_dir / d)

        print(f"[submit_experiment] Staged notebook and packages into {staging_dir}")
        print(f"[submit_experiment] Submitting box job '{client_key}' ({machine}, {hours}h limit)...")

        jid = c.submit_box(
            client_key=client_key,
            folder=staging_dir,
            entry=notebook_path.name,
            hours=hours,
            machine=machine,
            on_demand=on_demand,
            prefer_us=prefer_us,
            network=network,
            mounts=mounts,
            env=env,
            note=f"Competition run: {client_key}",
        )
        return jid


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Submit or monitor experiments on the team GCP GPU cluster.")
    parser.add_argument("--client-key", help="Unique client key identifier for the experiment")
    parser.add_argument("--dir", help="Directory containing experiment code to upload")
    parser.add_argument("--entry", help="Entry point script or notebook inside --dir")
    parser.add_argument("--notebook", help="Path to notebook to package and run directly")
    parser.add_argument("--hours", type=float, default=cfg.gcp_default_hours, help=f"Execution limit in hours (default: {cfg.gcp_default_hours})")
    parser.add_argument("--machine", default=cfg.gcp_default_machine, choices=["l4x4", "rtx6000x1", "rtx6000x4"],
                        help=f"Box profile (default: {cfg.gcp_default_machine})")
    parser.add_argument("--on-demand", action="store_true", default=cfg.gcp_on_demand,
                        help="Run on on-demand box (never preempted, costs ~1.7x Spot)")
    parser.add_argument("--network", action="store_true", help="Enable internet access inside box (for pip/downloads)")
    parser.add_argument("--status", help="Check status of a job (by client_key or job ID)")
    parser.add_argument("--logs", help="Tail live run.log of a job")
    parser.add_argument("--wait", help="Wait for a job to complete")
    parser.add_argument("--download", help="Download results of a job (client_key or job ID)")
    parser.add_argument("--out", default="./out", help="Output directory for --download")
    parser.add_argument("--mount", action="append", default=[], help="NAME=UPLOAD_ID mount earlier upload-dir")
    parser.add_argument("--env", action="append", default=[], help="VAR=VALUE environment variables")

    args = parser.parse_args()
    c = get_client()

    if args.status:
        v = c.job(args.status)
        print(summary(v))
        print(json.dumps(v["state"], indent=2))
        return

    if args.logs:
        print(c.logs(args.logs))
        return

    if args.wait:
        print(summary(c.wait(args.wait)))
        return

    if args.download:
        dest = Path(args.out)
        print(f"[submit_experiment] Downloading artifacts for '{args.download}' into {dest}...")
        c.download(args.download, dest, partial=True, gunzip=True)
        print(f"[submit_experiment] Done. Check {dest}/run.log")
        return

    mounts = dict(m.split("=", 1) for m in args.mount) if args.mount else {}
    env_vars = dict(e.split("=", 1) for e in args.env) if args.env else {}

    if args.notebook:
        nb_path = Path(args.notebook)
        if not nb_path.is_absolute():
            nb_path = PROJECT_ROOT / nb_path
        key = args.client_key or f"nb-{nb_path.stem[:20]}-{int(time.time())}"
        jid = submit_notebook_job(
            client_key=key,
            notebook_path=nb_path,
            hours=args.hours,
            machine=args.machine,
            on_demand=args.on_demand,
            prefer_us=cfg.gcp_prefer_us,
            network=args.network,
            mounts=mounts,
            env=env_vars,
        )
        print(f"[submit_experiment] Job ID: {jid}")
        print(f"[submit_experiment] Monitor with: python tools/team_gcp/submit_experiment.py --status {key}")
        print(f"[submit_experiment] Download with: python tools/team_gcp/submit_experiment.py --download {key} --out ./results/{key}")
    elif args.dir and args.entry and args.client_key:
        print(f"[submit_experiment] Submitting folder {args.dir}...")
        jid = c.submit_box(
            client_key=args.client_key,
            folder=Path(args.dir),
            entry=args.entry,
            hours=args.hours,
            machine=args.machine,
            on_demand=args.on_demand,
            prefer_us=cfg.gcp_prefer_us,
            network=args.network,
            mounts=mounts,
            env=env_vars,
            note=f"Competition run: {args.client_key}",
        )
        print(f"[submit_experiment] Job ID: {jid}")
        print(f"[submit_experiment] Monitor with: python tools/team_gcp/submit_experiment.py --status {args.client_key}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
