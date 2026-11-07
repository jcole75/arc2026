#!/usr/bin/env python3
"""Unified CLI Runner for Kaggle Competition Starter.

Single command entry point for managing code datasets, kernels, submissions,
and team GCP GPU box jobs.

Commands:
    python run.py config                  Show current competition settings
    python run.py dataset push            Package & upload code to private Kaggle dataset
    python run.py kernel export           Build clean kernel bundle under dist/
    python run.py kernel push             Export and push kernel to Kaggle
    python run.py kernel watch            Watch active kernel run or competition submission
    python run.py gcp me                  View team GCP quota, daily spend & pricing
    python run.py gcp submit              Submit notebook or folder to team GCP GPU box
    python run.py gcp status <job>        Inspect status of a GCP box job
    python run.py gcp logs <job>          Tail live logs of a GCP box job
    python run.py gcp download <job> [dir] Download results from GCP box
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config


def cmd_config(args: argparse.Namespace) -> None:
    cfg = get_config()
    print("=" * 60)
    print(" Kaggle Competition Configuration (competition.yaml)")
    print("=" * 60)
    print(f"Competition Name : {cfg.competition_name}")
    print(f"Kaggle Username  : {cfg.kaggle_username}")
    print(f"Code Dataset ID  : {cfg.code_dataset_id}")
    print(f"Kernel ID        : {cfg.kernel_id}")
    print(f"Kernel Notebook  : {cfg.kernel_notebook}")
    print(f"Accelerator      : {cfg.kernel_accelerator}")
    print(f"Dataset Sources  : {cfg.dataset_sources}")
    print(f"Model Sources    : {cfg.model_sources}")
    print("-" * 60)
    print(f"Team GCP API     : {cfg.gcp_api_url}")
    print(f"Team GCP Machine : {cfg.gcp_default_machine} (on_demand={cfg.gcp_on_demand})")
    print(f"Team GCP Key Path: {cfg.gcp_key_path}")
    print("=" * 60)


def cmd_dataset(args: argparse.Namespace) -> None:
    from tools.kaggle.upload_dataset import upload_dataset
    cfg = get_config()
    if args.action == "push":
        upload_dataset(
            dataset_id=args.id or cfg.code_dataset_id,
            source_dir=Path(args.dir or PROJECT_ROOT),
            title=args.title or cfg.code_dataset_title,
            message=args.message,
            is_private=not args.public,
        )


def cmd_kernel(args: argparse.Namespace) -> None:
    cfg = get_config()
    nb_path = Path(args.notebook or cfg.kernel_notebook)
    if not nb_path.is_absolute():
        nb_path = PROJECT_ROOT / nb_path

    if args.action == "export":
        from tools.kaggle.export_kernel import export_kernel_bundle
        export_kernel_bundle(
            notebook_path=nb_path,
            kernel_id=args.id or cfg.kernel_id,
            title=args.title or cfg.kernel_title,
            competition_source=args.competition or cfg.competition_name,
            dataset_sources=cfg.dataset_sources,
            model_sources=cfg.model_sources,
            accelerator=args.accelerator or cfg.kernel_accelerator,
            is_private=cfg.kernel_private,
            enable_gpu=cfg.kernel_enable_gpu,
            enable_internet=cfg.kernel_enable_internet,
        )
    elif args.action == "push":
        from tools.kaggle.push_kernel import export_kernel_bundle, push_kernel
        dist = export_kernel_bundle(
            notebook_path=nb_path,
            kernel_id=args.id or cfg.kernel_id,
            title=args.title or cfg.kernel_title,
            competition_source=args.competition or cfg.competition_name,
            dataset_sources=cfg.dataset_sources,
            model_sources=cfg.model_sources,
            accelerator=args.accelerator or cfg.kernel_accelerator,
            is_private=cfg.kernel_private,
            enable_gpu=cfg.kernel_enable_gpu,
            enable_internet=cfg.kernel_enable_internet,
        )
        push_kernel(dist, args.id or cfg.kernel_id)
    elif args.action == "watch":
        from tools.kaggle.watch_submission import watch_competition, watch_kernel
        if args.submission and cfg.competition_name != "competition-slug":
            watch_competition(args.competition or cfg.competition_name, poll_interval=args.interval)
        else:
            watch_kernel(args.id or cfg.kernel_id, poll_interval=args.interval)


def cmd_gcp(args: argparse.Namespace) -> None:
    cfg = get_config()
    from tools.team_gcp.boxjobs import Client, summary
    c = Client(url=cfg.gcp_api_url)

    if args.action == "me":
        print(json.dumps(c.get("/v1/me"), indent=2))
    elif args.action == "submit":
        from tools.team_gcp.submit_experiment import submit_notebook_job
        nb_path = Path(args.notebook or cfg.kernel_notebook)
        if not nb_path.is_absolute():
            nb_path = PROJECT_ROOT / nb_path
        key = args.client_key or f"exp-{nb_path.stem[:18]}-{int(time.time())}"
        jid = submit_notebook_job(
            client_key=key,
            notebook_path=nb_path,
            hours=args.hours or cfg.gcp_default_hours,
            machine=args.machine or cfg.gcp_default_machine,
            on_demand=args.on_demand or cfg.gcp_on_demand,
            prefer_us=cfg.gcp_prefer_us,
            network=args.network,
        )
        print(f"[run.py] Launched GCP box job '{key}' [ID: {jid}]")
        print(f"[run.py] Monitor with: python run.py gcp status {key}")
    elif args.action == "status":
        v = c.job(args.job)
        print(summary(v))
        print(json.dumps(v["state"], indent=2))
    elif args.action == "logs":
        print(c.logs(args.job))
    elif args.action == "wait":
        print(summary(c.wait(args.job)))
    elif args.action == "download":
        dest = Path(args.out or f"./results/{args.job}")
        print(f"[run.py] Downloading artifacts for '{args.job}' into {dest}...")
        c.download(args.job, dest, partial=True, gunzip=True)
        print(f"[run.py] Done. Outputs in {dest}")
    elif args.action == "cancel":
        print(json.dumps(c.cancel(args.job)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    # config
    sub.add_parser("config", help="Print active competition configuration")

    # dataset
    p_data = sub.add_parser("dataset", help="Manage Kaggle code datasets")
    sub_data = p_data.add_subparsers(dest="action", required=True)
    p_dpush = sub_data.add_parser("push", help="Package & upload code dataset")
    p_dpush.add_argument("--id", help="Override dataset ID")
    p_dpush.add_argument("--dir", help="Directory to package (default: repo root)")
    p_dpush.add_argument("--title", help="Dataset title")
    p_dpush.add_argument("-m", "--message", default="Update code dataset", help="Commit message")
    p_dpush.add_argument("--public", action="store_true", help="Make dataset public")

    # kernel
    p_kern = sub.add_parser("kernel", help="Export, push, and watch Kaggle kernels")
    sub_kern = p_kern.add_subparsers(dest="action", required=True)

    p_kexp = sub_kern.add_parser("export", help="Export kernel bundle under dist/")
    p_kexp.add_argument("--notebook", help="Notebook path")
    p_kexp.add_argument("--id", help="Kernel ID")
    p_kexp.add_argument("--title", help="Kernel title")
    p_kexp.add_argument("--competition", help="Competition slug")
    p_kexp.add_argument("--accelerator", help="GPU Accelerator (e.g. l4x4, t4, p100)")

    p_kpush = sub_kern.add_parser("push", help="Export and push kernel to Kaggle")
    p_kpush.add_argument("--notebook", help="Notebook path")
    p_kpush.add_argument("--id", help="Kernel ID")
    p_kpush.add_argument("--title", help="Kernel title")
    p_kpush.add_argument("--competition", help="Competition slug")
    p_kpush.add_argument("--accelerator", help="GPU Accelerator (e.g. l4x4, t4, p100)")

    p_kwatch = sub_kern.add_parser("watch", help="Watch running kernel or competition submission")
    p_kwatch.add_argument("--id", help="Kernel ID to watch")
    p_kwatch.add_argument("--competition", help="Competition slug to watch")
    p_kwatch.add_argument("--submission", action="store_true", help="Watch competition submissions instead of kernel")
    p_kwatch.add_argument("--interval", type=int, default=30, help="Polling interval seconds")

    # gcp
    p_gcp = sub.add_parser("gcp", help="Team GCP GPU box operations")
    sub_gcp = p_gcp.add_subparsers(dest="action", required=True)

    sub_gcp.add_parser("me", help="Check team GCP account, daily spend & pricing")

    p_gsub = sub_gcp.add_parser("submit", help="Submit notebook to team GCP GPU box")
    p_gsub.add_argument("--client-key", help="Unique client key identifier")
    p_gsub.add_argument("--notebook", help="Notebook to submit")
    p_gsub.add_argument("--hours", type=float, help="Time limit in hours")
    p_gsub.add_argument("--machine", choices=["l4x4", "rtx6000x1", "rtx6000x4"], help="Box profile")
    p_gsub.add_argument("--on-demand", action="store_true", help="Use on-demand box instead of spot")
    p_gsub.add_argument("--network", action="store_true", help="Enable internet access inside box")

    p_gst = sub_gcp.add_parser("status", help="Get job status")
    p_gst.add_argument("job", help="Client key or Job ID")

    p_glog = sub_gcp.add_parser("logs", help="Tail live run.log")
    p_glog.add_argument("job", help="Client key or Job ID")

    p_gwt = sub_gcp.add_parser("wait", help="Wait for job completion")
    p_gwt.add_argument("job", help="Client key or Job ID")

    p_gdl = sub_gcp.add_parser("download", help="Download job output artifacts")
    p_gdl.add_argument("job", help="Client key or Job ID")
    p_gdl.add_argument("out", nargs="?", default=None, help="Output directory")

    p_gcan = sub_gcp.add_parser("cancel", help="Cancel running job")
    p_gcan.add_argument("job", help="Client key or Job ID")

    args = parser.parse_args()

    if args.cmd == "config":
        cmd_config(args)
    elif args.cmd == "dataset":
        cmd_dataset(args)
    elif args.cmd == "kernel":
        cmd_kernel(args)
    elif args.cmd == "gcp":
        cmd_gcp(args)


if __name__ == "__main__":
    import time
    main()
