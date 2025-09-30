"""Command-line entry point for the scaling meta-tool."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import suppress
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import textwrap

from . import docs as docs_helper
from . import reporting, runner, state


RUN_PRESETS = {
    "test": Path("skypilot/arc_t5gemma_pretrain_test.yaml"),
    "test_codet5_small": Path("skypilot/arc_codet5_small_pretrain_test.yaml"),
    "full": Path("skypilot/arc_t5gemma_pretrain.yaml"),
}


def _sanitize_job_name(name: str) -> str:
    """Return a SkyPilot-safe job name derived from user input."""
    cleaned = re.sub(r"\s+", "-", name.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", cleaned)
    cleaned = re.sub(r"-+", "-", cleaned)
    cleaned = cleaned.strip("-_.")
    if not cleaned:
        cleaned = "run"
    if len(cleaned) > 63:
        cleaned = cleaned[:63]
    cleaned = cleaned.rstrip("-_.")
    if not cleaned:
        cleaned = "run"
    if not cleaned[0].isalpha():
        cleaned = f"run-{cleaned}"
    cleaned = cleaned[:63]
    cleaned = cleaned.rstrip("-_.")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "run"
    return cleaned


def _preset_descriptions() -> str:
    items = []
    for name, path in RUN_PRESETS.items():
        resolved = path.resolve()
        exists = " (missing)" if not resolved.exists() else ""
        items.append(f"  {name:<8} -> {resolved}{exists}")
    return "\n".join(items)


def _resolve_preset(name: str) -> Path:
    if name in RUN_PRESETS:
        return RUN_PRESETS[name]
    candidate = Path(name)
    if candidate.exists():
        return candidate
    raise SystemExit(f"Preset '{name}' not found and file does not exist.")


def _parse_env_overrides(values: Iterable[str]) -> list[str]:
    overrides: list[str] = []
    for item in values:
        if "=" not in item:
            raise SystemExit(f"Invalid --env override '{item}'. Use KEY=VALUE format.")
        overrides.append(item)
    return overrides


def _find_synced_job_dir(job_id: str) -> Path | None:
    base = Path.home() / "sky_logs" / "managed_jobs"
    if not base.exists():
        return None
    for candidate in base.rglob(f"{job_id}-*"):
        if candidate.is_dir():
            return candidate
    return None


def _lookup_job_id(job_name: str) -> str | None:
    try:
        result = runner.run(
            ["sky", "jobs", "queue", "--verbose"],
            capture_output=True,
            stream_output=False,
            echo=False,
        )
    except runner.CommandError as err:
        print(f"⚠️ Failed to query job queue: {err}", file=sys.stderr)
        return None
    output = getattr(result, "stdout", "") or ""
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or not stripped[0].isdigit():
            continue
        parts = stripped.split()
        if len(parts) > 3 and parts[3] == job_name:
            return parts[0]
    return None


def _harvest_csv_from_logs(synced_dir: Path, target_dir: Path, dry_run: bool) -> bool:
    """
    Parse CSV data from log files and create scaling directory.

    Returns True if CSV data was successfully extracted, False otherwise.
    """
    print(f"🔍 Parsing CSV data from log files in {synced_dir}...")

    if dry_run:
        print("[DRY RUN] Would parse CSV data from logs")
        return True

    # Look for log files in synced directory
    log_files = []
    for pattern in ["*.log", "*/*.log", "*/*/*.log"]:
        log_files.extend(synced_dir.glob(pattern))

    if not log_files:
        print("⚠️ No log files found in synced directory")
        return False

    # Create scaling directory
    scaling_dir = target_dir / "scaling"
    scaling_dir.mkdir(parents=True, exist_ok=True)

    csv_files_created = 0

    # Parse each log file
    for log_file in log_files:
        print(f"📄 Parsing {log_file.name}...")
        try:
            with log_file.open("r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            # Extract scaling metrics CSV
            if "SCALING_CSV_START:" in content and "SCALING_CSV_END:" in content:
                csv_content = _extract_csv_section(content, "SCALING_CSV_START:", "SCALING_CSV_END:")
                if csv_content:
                    csv_file = scaling_dir / "scaling_metrics.csv"
                    with csv_file.open("w") as f:
                        f.write(csv_content)
                    print(f"✅ Extracted scaling_metrics.csv ({len(csv_content)} chars)")
                    csv_files_created += 1

            # Extract TTFT task metrics CSV
            if "TTFT_CSV_START:" in content and "TTFT_CSV_END:" in content:
                csv_content = _extract_csv_section(content, "TTFT_CSV_START:", "TTFT_CSV_END:")
                if csv_content:
                    csv_file = scaling_dir / "ttft_task_metrics.csv"
                    with csv_file.open("w") as f:
                        f.write(csv_content)
                    print(f"✅ Extracted ttft_task_metrics.csv ({len(csv_content)} chars)")
                    csv_files_created += 1

            # Extract summary JSONL
            if "SUMMARY_START:" in content and "SUMMARY_END:" in content:
                summary_content = _extract_csv_section(content, "SUMMARY_START:", "SUMMARY_END:")
                if summary_content:
                    summary_file = scaling_dir / "summaries.jsonl"
                    with summary_file.open("w") as f:
                        f.write(summary_content)
                    print(f"✅ Extracted summaries.jsonl ({len(summary_content)} chars)")
                    csv_files_created += 1

        except Exception as e:
            print(f"⚠️ Failed to parse {log_file.name}: {e}")
            continue

    if csv_files_created > 0:
        print(f"✅ Successfully extracted {csv_files_created} CSV/data files to {scaling_dir}")
        return True
    else:
        print("⚠️ No CSV data found in any log files")
        return False


def _strip_terminal_codes(text: str) -> str:
    """Remove terminal color codes and control sequences from text."""
    # Remove ANSI escape sequences
    ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
    text = ansi_escape.sub("", text)

    # Remove logging prefixes like "(run-500k-100k-5k-2b-2b, pid=6220) " at the beginning of lines
    prefix_pattern = re.compile(r"^\([^)]+\)\s*", re.MULTILINE)
    text = prefix_pattern.sub("", text)

    # Remove lines that are just emojis or special characters (artifacts from log processing)
    lines = text.split("\n")
    clean_lines = []
    for line in lines:
        # Skip lines that are empty or contain only emojis/special chars without commas
        stripped_line = line.strip()
        if stripped_line and ("," in stripped_line or "run_id" in stripped_line):
            clean_lines.append(line)

    return "\n".join(clean_lines)


def _extract_csv_section(content: str, start_marker: str, end_marker: str) -> str | None:
    """Extract CSV content between start and end markers."""
    start_pos = content.find(start_marker)
    if start_pos == -1:
        return None

    # Find the end of the start marker line
    start_line_end = content.find("\n", start_pos)
    if start_line_end == -1:
        return None

    end_pos = content.find(end_marker, start_line_end)
    if end_pos == -1:
        return None

    # Extract content between markers
    csv_content = content[start_line_end + 1 : end_pos].strip()

    # Strip terminal control sequences from the CSV content
    csv_content = _strip_terminal_codes(csv_content)

    return csv_content if csv_content else None


def _send_codex_prompt(prompt: str) -> None:
    command = ["codex", "--dangerously-bypass-approvals-and-sandbox", prompt]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        print("Codex CLI not found on PATH; install codex or adjust the configuration.", file=sys.stderr)
    except subprocess.CalledProcessError as exc:
        print(f"Codex command failed (exit {exc.returncode}).", file=sys.stderr)


def _request_codex_fix(*, intended: str, happened: str, desired: str, context: str | None = None) -> None:
    # Make codex calls optional via environment variable
    if os.environ.get("ARC_ENABLE_CODEX_FIX", "").lower() not in ("1", "true", "yes"):
        return

    sections = [
        "I intended to:",
        intended.strip(),
        "\nWhat happened:",
        happened.strip(),
        "\nPlease fix this so that:",
        desired.strip(),
    ]
    if context:
        ctx = textwrap.dedent(context).strip()
        if ctx:
            sections.append("\nContext:")
            sections.append(ctx)
    prompt = "\n".join(sections)
    _send_codex_prompt(prompt)


def _wait_for_completion(job_id: str) -> bool:
    print(f"Waiting for job {job_id} to finish... (Ctrl+C to stop)")
    try:
        runner.run(["sky", "jobs", "logs", job_id, "--follow"], capture_output=False)
        return True
    except KeyboardInterrupt:
        print("⏹️ Wait interrupted by user; continuing without automation.")
        return False
    except runner.CommandError as err:
        combined_err = "\n".join(part for part in (err.stdout.strip(), err.stderr.strip()) if part)
        if combined_err:
            print(combined_err)
        print(err)
        _request_codex_fix(
            intended=f"Monitor SkyPilot job {job_id} until completion",
            happened=f"`sky jobs logs --follow` failed: {err}",
            desired="Allow the tool to wait for job completion so post-run automation can continue.",
            context=combined_err,
        )
        return False


def _run_subcommand(args_list: list[str]) -> None:
    with suppress(SystemExit):
        main(args_list)


def _handle_launch(args: argparse.Namespace) -> None:
    preset_path = _resolve_preset(args.preset)
    print(f"Using preset file: {preset_path.resolve()}")
    command: list[str] = [
        "sky",
        "jobs",
        "launch",
        "-y",
    ]
    raw_job_name = args.name or (args.label or None)
    sanitized_job_name: str | None = None
    if raw_job_name:
        sanitized_job_name = _sanitize_job_name(raw_job_name)
        if sanitized_job_name != raw_job_name:
            print(f"Using job name '{sanitized_job_name}' (sanitised from '{raw_job_name}')")
        else:
            print(f"Using job name '{sanitized_job_name}'")
        command.extend(["-n", sanitized_job_name])
    if args.detach:
        command.append("--detach-run")
    for override in _parse_env_overrides(args.env or []):
        command.extend(["--env", override])
    command.append(str(preset_path))
    if args.label:
        state.record(args.label, job_id=None, preset=args.preset, job_name=sanitized_job_name)
    print(f"Submitting SkyPilot job with preset '{args.preset}'...")
    try:
        result = runner.run(
            command,
            dry_run=args.dry_run,
            capture_output=True,
            stream_output=not args.dry_run,
        )
    except runner.CommandError as err:
        combined_err = "\n".join(part for part in (err.stdout.strip(), err.stderr.strip()) if part)
        if combined_err:
            print(combined_err)
        print(err)
        _request_codex_fix(
            intended=f"Launch SkyPilot preset '{args.preset}' with label '{args.label}'",
            happened=f"SkyPilot launch failed: {err}",
            desired="The job should launch successfully and report its id so it can be tracked.",
            context=combined_err,
        )
        return
    if args.dry_run:
        return
    stdout = getattr(result, "stdout", "") or ""
    job_id: str | None = None
    for pattern in (
        r"Job submitted:\s*(\d+)",
        r"Managed job [^:]+:\s*(\d+)",
        r"Job ID:\s*(\d+)",
    ):
        found = re.search(pattern, stdout)
        if found:
            job_id = found.group(1)
            break
    if job_id and args.label:
        state.record(args.label, job_id, preset=args.preset, job_name=sanitized_job_name)
        print(f"Recorded run '{args.label}' with job id {job_id}")
    elif args.label and not job_id:
        message = "Launch completed but job id not detected; record manually with 'arc-scale tag'."
        print(message)
        _request_codex_fix(
            intended=f"Launch SkyPilot preset '{args.preset}' and track it as '{args.label}'",
            happened="SkyPilot output did not include a parseable job id.",
            desired="Update the automation so the job id is captured automatically after launch.",
            context=stdout[-1000:],
        )

    should_wait = args.await_completion or args.auto_harvest or args.auto_report
    print(f"🚀 Job launch completed. Job ID: {job_id}")
    if should_wait:
        print("⏳ Automation enabled - preparing to wait for completion...")
        resolved_job_id = job_id
        if not resolved_job_id and sanitized_job_name:
            resolved_job_id = _lookup_job_id(sanitized_job_name)
        if not resolved_job_id:
            msg = "Unable to determine job id; skipping wait/harvest/report automation."
            print(msg)
            _request_codex_fix(
                intended=f"Run automation for preset '{args.preset}' launched with label '{args.label}'",
                happened="Job id could not be resolved after launch, so automation steps were skipped.",
                desired="Expose the job id so the tool can wait, harvest, and report automatically.",
            )
            return
        target_identifier = args.label or resolved_job_id
        print(f"🏃 Starting automated workflow for '{target_identifier}' (job {resolved_job_id})")
        if not _wait_for_completion(resolved_job_id):
            print("⚠️ Wait was interrupted or failed. Automation stopped.")
            return
        print("✅ Job completed successfully! Proceeding with automation...")
        if args.auto_harvest:
            _run_subcommand(["harvest", target_identifier])
        if args.auto_report:
            report_args = ["report", target_identifier]
            if args.auto_report_update_plan:
                report_args.append("--update-plan")
            if args.auto_report_note:
                report_args.extend(["--note", args.auto_report_note])
            _run_subcommand(report_args)


def _handle_status(args: argparse.Namespace) -> None:
    command: list[str] = ["sky", "jobs", "queue"]
    runner.run(command, dry_run=args.dry_run, stream_output=not args.dry_run)


def _handle_history(_: argparse.Namespace) -> None:
    runs = state.list_runs()
    if not runs:
        print("No cached runs yet. Launch with --label to record entries.")
        return
    for label, info in sorted(runs.items()):
        job_id = info.get("job_id", "?")
        job_name = info.get("job_name", "-")
        preset = info.get("preset", "?")
        task_id = info.get("task_id", "-")
        print(f"{label}: job={job_id} name={job_name} task={task_id} preset={preset}")


def _handle_menu(_: argparse.Namespace) -> None:
    menu_text = """
=== ARC Scale Menu ===
[1] Launch preset
[2] Show queue status
[3] List cached runs
[4] Harvest run
[5] Generate report
[6] Send prompt to Codex
[7] List available presets
[H] Show this menu
[Q] Quit
(Type an arc-scale command such as 'launch test --label run1' to run it directly.)
"""
    print(menu_text)
    while True:
        choice = input("arc-scale> ").strip()
        if not choice:
            continue
        lower = choice.lower()
        if lower in {"q", "quit", "exit"}:
            break
        if lower in {"h", "help"}:
            print(menu_text)
            continue
        if (
            lower.startswith("launch ")
            or lower.startswith("status")
            or lower.startswith("harvest ")
            or lower.startswith("report ")
            or lower.startswith("history")
            or lower.startswith("tag ")
        ):
            try:
                args_list = shlex.split(choice)
            except ValueError as parse_err:
                print(f"Unable to parse command: {parse_err}")
                continue
            _run_subcommand(args_list)
            continue
        if lower == "1":
            print("Available presets:\n" + _preset_descriptions())
            preset = input("Preset (test/full or path): ").strip() or "test"
            label = input("Label (optional): ").strip()
            args = ["launch", preset]
            if label:
                args.extend(["--label", label])
            wait_flag = input("Wait for completion now? (y/N): ").strip().lower() == "y"
            if wait_flag:
                args.append("--await-completion")
                if input("Harvest when done? (y/N): ").strip().lower() == "y":
                    args.append("--auto-harvest")
                if input("Generate report when done? (y/N): ").strip().lower() == "y":
                    args.append("--auto-report")
                    if input("Update plan with the report? (y/N): ").strip().lower() == "y":
                        args.append("--auto-report-update-plan")
                    note = input("Report note (optional): ").strip()
                    if note:
                        args.extend(["--auto-report-note", note])
            _run_subcommand(args)
        elif lower == "2":
            _run_subcommand(["status"])
        elif lower == "3":
            _run_subcommand(["history"])
        elif lower == "4":
            identifier = input("Run label or job id: ").strip()
            if identifier:
                _run_subcommand(["harvest", identifier])
        elif lower == "5":
            identifier = input("Run label or job id: ").strip()
            if not identifier:
                continue
            args = ["report", identifier]
            plan = input("Update plan? (y/N): ").strip().lower()
            if plan == "y":
                args.append("--update-plan")
                note = input("Note (optional): ").strip()
                if note:
                    args.extend(["--note", note])
            _run_subcommand(args)
        elif lower == "6":
            prompt = input("Prompt for Codex: ").strip()
            if prompt:
                _send_codex_prompt(prompt)
        elif lower == "7":
            print("Available presets:\n" + _preset_descriptions())
        else:
            print("Unknown selection; type 'h' for the menu, an arc-scale command, or 'q' to quit.")


def _handle_tag(args: argparse.Namespace) -> None:
    state.record(args.label, args.job_id, task_id=args.task_id, preset=args.preset)
    print(f"Stored run mapping for '{args.label}' -> job {args.job_id}")


def _extract_task_id_from_job_id(job_id: str) -> str | None:
    """
    Find the SkyPilot task ID by looking for run_* directories in sky_logs/managed_jobs.

    SkyPilot creates task directories with pattern: run_{timestamp}_{hash}_{job_name}
    This directory name is the SKYPILOT_TASK_ID value used in environment variables.
    """
    base = Path.home() / "sky_logs" / "managed_jobs"
    if not base.exists():
        return None

    # Look for run_ directories (these are the actual task directories)
    import re

    run_pattern = re.compile(r"run_\d{8}_\d{6}_[a-f0-9]+_")

    for candidate in base.iterdir():
        if candidate.is_dir() and run_pattern.match(candidate.name):
            # Check if this might be associated with our job_id
            # The directory name format is: run_{timestamp}_{hash}_{job_name}
            # We can try to correlate by looking at timestamps
            return candidate.name

    # If no clear match, return the most recent run_ directory
    run_dirs = [d for d in base.iterdir() if d.is_dir() and run_pattern.match(d.name)]
    if run_dirs:
        # Sort by modification time, return most recent
        run_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        return run_dirs[0].name

    return None


def _harvest_training_logs_from_nfs(job_id: str, synced_dir: Path, target_dir: Path, dry_run: bool) -> bool:
    """
    Attempt to retrieve training logs from NFS mount using scp via cluster SSH.

    Returns True if training logs were successfully retrieved, False otherwise.
    """
    try:
        # Try to extract task ID from managed_jobs directory names
        task_id = _extract_task_id_from_job_id(job_id)

        if not task_id:
            print(f"⚠️ Could not find task ID for job {job_id}")
            return False

        # Get cluster name from sky jobs queue
        cluster_name = None
        try:
            result = runner.run(
                ["sky", "jobs", "queue"],
                capture_output=True,
                stream_output=False,
                echo=False,
            )
            output = getattr(result, "stdout", "") or ""
            for line in output.splitlines():
                parts = line.strip().split()
                if len(parts) > 0 and parts[0] == job_id and len(parts) > 2:
                    cluster_name = parts[2]
                    break
        except runner.CommandError:
            pass

        if not cluster_name:
            print(f"⚠️ Could not find cluster name for job {job_id}")
            return False

        # Path on NFS where training logs should be
        nfs_training_logs_path = f"/mnt/logs/{task_id}/training_logs"

        print(f"🔍 Found task ID: {task_id}, cluster: {cluster_name}")
        print(f"📦 Attempting to retrieve training logs from NFS: {nfs_training_logs_path}")

        if dry_run:
            print("[DRY RUN] Would retrieve training logs from NFS")
            return True

        # Check if training logs exist on NFS
        check_cmd = [
            "sky",
            "exec",
            cluster_name,
            f"test -d {nfs_training_logs_path} && echo 'EXISTS' || echo 'NOT_FOUND'",
        ]
        try:
            result = runner.run(check_cmd, capture_output=True, stream_output=False, echo=True)
            output = getattr(result, "stdout", "") or ""
            if "EXISTS" not in output:
                print(f"⚠️ Training logs directory not found at {nfs_training_logs_path}")
                return False
        except runner.CommandError:
            print("⚠️ Failed to check for training logs on cluster")
            return False

        # Create local target directory
        local_training_logs = target_dir / "training_logs"
        local_training_logs.mkdir(parents=True, exist_ok=True)

        # Use scp via SSH to copy files from NFS mount
        # The cluster SSH config is managed by SkyPilot, so we can use: scp <cluster>:<path> <local>
        print("📥 Downloading training logs via scp...")
        try:
            scp_cmd = ["scp", "-r", f"{cluster_name}:{nfs_training_logs_path}/", str(local_training_logs) + "/"]
            runner.run(scp_cmd, capture_output=False, stream_output=True, echo=True)

            # Check if any CSV files were downloaded
            csv_files = list(local_training_logs.glob("*.csv"))
            if csv_files:
                print(f"✅ Retrieved {len(csv_files)} training log CSV file(s) from NFS")
                for csv_file in csv_files:
                    print(f"   - {csv_file.name}")
                return True
            else:
                print("⚠️ No CSV files found in retrieved training logs")
                return False

        except runner.CommandError as e:
            print(f"⚠️ Failed to scp training logs from cluster: {e}")
            return False

    except Exception as e:
        print(f"⚠️ Error retrieving training logs from NFS: {e}")
        return False


def _handle_harvest(args: argparse.Namespace) -> None:
    resolved = state.resolve_with_label(args.identifier)
    if not resolved:
        message = "Identifier not found. Use 'arc-scale history' to list cached runs, or tag the job first."
        print(message, file=sys.stderr)
        _request_codex_fix(
            intended=f"Harvest scaling artifacts for identifier '{args.identifier}'",
            happened="The identifier does not exist in the local cache, so harvest cannot proceed.",
            desired="Locate the correct run automatically or provide steps to tag it before harvesting.",
        )
        sys.exit(1)
    label, entry = resolved
    job_name = entry.get("job_name")
    job_id = entry.get("job_id")
    if not job_id and job_name:
        looked_up = _lookup_job_id(job_name)
        if looked_up:
            job_id = looked_up
            state.record(
                label, job_id=job_id, task_id=entry.get("task_id"), preset=entry.get("preset"), job_name=job_name
            )
            entry["job_id"] = job_id
    if not job_id:
        message = "Cached run is missing the job id; re-tag it with 'arc-scale tag'."
        print(message, file=sys.stderr)
        _request_codex_fix(
            intended=f"Harvest scaling artifacts for run '{label}'",
            happened="The cached entry lacks a job id even after attempting lookup by job name.",
            desired="Recover the job id automatically so the harvest can continue.",
        )
        sys.exit(1)
    target_dir = Path(args.output_dir or (Path("artifacts/scaling_runs") / job_id))
    target_dir.mkdir(parents=True, exist_ok=True)
    sync_command = ["sky", "jobs", "logs", job_id, "--sync-down", "--no-follow"]
    runner.run(sync_command, dry_run=args.dry_run)
    if args.dry_run:
        return
    synced_dir = _find_synced_job_dir(job_id)
    if not synced_dir:
        message = (
            "Synced logs not found under ~/sky_logs. Run 'sky jobs logs"
            f" {job_id} --sync-down --no-follow' manually and retry."
        )
        print(message, file=sys.stderr)
        _request_codex_fix(
            intended=f"Harvest scaling artifacts for job {job_id}",
            happened="After syncing logs, the expected directories were missing under ~/sky_logs.",
            desired="Ensure the logs are synced locally so harvest can copy the scaling artifacts.",
        )
        sys.exit(1)
    copies = [
        ("scaling", "scaling"),
        ("run_logs", "run_logs"),
        ("session_logs", "session_logs"),
        ("training_logs", "training_logs"),
    ]
    scaling_copied = False
    training_logs_copied = False
    for name, dest_name in copies:
        src = synced_dir / name
        if src.exists():
            shutil.copytree(src, target_dir / dest_name, dirs_exist_ok=True)
            if name == "scaling":
                scaling_copied = True
            if name == "training_logs":
                training_logs_copied = True
    run_log_src = synced_dir / "run.log"
    if run_log_src.exists():
        shutil.copy2(run_log_src, target_dir / "run.log")
    if not scaling_copied:
        print("⚠️ No scaling directory found in synced logs; attempting log parsing...")
        scaling_copied = _harvest_csv_from_logs(synced_dir, target_dir, args.dry_run)
        if not scaling_copied:
            message = (
                "⚠️ No scaling CSV data found in synced logs or log files; ensure the job "
                "exported metrics or that the run completed in scaling mode."
            )
            print(message)
            _request_codex_fix(
                intended=f"Harvest scaling metrics for job {job_id}",
                happened="Neither synced logs nor log files contained scaling CSV data.",
                desired="Export the scaling metrics to logs during the run so harvest can parse them automatically.",
            )

    # Attempt to retrieve training logs from NFS if not already copied
    if not training_logs_copied:
        print("⚠️ No training_logs directory found in synced logs; attempting to retrieve from NFS...")
        training_logs_copied = _harvest_training_logs_from_nfs(job_id, synced_dir, target_dir, args.dry_run)
        if not training_logs_copied:
            print(
                "⚠️ Training logs not found on NFS; they may not have been created or "
                "NFS is not accessible from this machine."
            )

    print(f"Harvest complete: {target_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arc-scale", description="Scaling run meta-tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    launch = subparsers.add_parser("launch", help="Launch a SkyPilot scaling job")
    launch.add_argument("preset", help="Preset name or path to a SkyPilot YAML")
    launch.add_argument("--name", help="Managed job name override", default=None)
    launch.add_argument("--label", help="Optional key for local state cache", default=None)
    launch.add_argument("--env", action="append", help="Extra KEY=VALUE overrides", default=[])
    launch.add_argument("--detach", action="store_true", help="Detach immediately after submission")
    launch.add_argument("--await-completion", action="store_true", help="Wait for the job to finish before returning")
    launch.add_argument("--auto-harvest", action="store_true", help="Harvest logs automatically after completion")
    launch.add_argument(
        "--auto-report", action="store_true", help="Generate a scaling report automatically after completion"
    )
    launch.add_argument(
        "--auto-report-update-plan", action="store_true", help="Update the scaling run plan when auto-reporting"
    )
    launch.add_argument("--auto-report-note", help="Note to include in the auto-generated report", default=None)
    launch.add_argument("--dry-run", action="store_true", help="Print command instead of running")
    launch.set_defaults(func=_handle_launch)

    status = subparsers.add_parser("status", help="Show managed job queue")
    status.add_argument("--dry-run", action="store_true")
    status.set_defaults(func=_handle_status)

    history = subparsers.add_parser("history", help="List cached run metadata")
    history.set_defaults(func=_handle_history)

    menu = subparsers.add_parser("menu", help="Interactive menu interface")
    menu.set_defaults(func=_handle_menu)

    presets = subparsers.add_parser("presets", help="List built-in launch presets")
    presets.set_defaults(func=lambda args: print("Available presets:\n" + _preset_descriptions()))

    tag = subparsers.add_parser("tag", help="Record job/task ids for a run label")
    tag.add_argument("label")
    tag.add_argument("job_id")
    tag.add_argument("--task-id", dest="task_id", default=None, help="SkyPilot task directory id")
    tag.add_argument("--preset", default=None, help="Preset associated with the run")
    tag.set_defaults(func=_handle_tag)

    harvest = subparsers.add_parser("harvest", help="Download metrics and checkpoints for a run")
    harvest.add_argument("identifier", help="Run label, job id, or task id")
    harvest.add_argument("--output-dir", help="Local destination directory")
    harvest.add_argument("--dry-run", action="store_true")
    harvest.set_defaults(func=_handle_harvest)

    report = subparsers.add_parser("report", help="Summarise harvested scaling metrics")
    report.add_argument("identifier", help="Run label, job id, or task id")
    report.add_argument("--path", help="Override local run directory")
    report.add_argument("--output-dir", help="Directory for generated markdown summary")
    report.add_argument("--output-label", help="Filename prefix for report")
    report.add_argument("--update-plan", action="store_true", help="Append summary to docs/SCALING_RUN_PLAN.md")
    report.add_argument("--plan-path", help="Override scaling plan document path")
    report.add_argument("--note", help="Additional note to include in the plan entry")
    report.set_defaults(func=_handle_report)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()


def _handle_report(args: argparse.Namespace) -> None:
    resolved = state.resolve_with_label(args.identifier)
    if resolved:
        label, entry = resolved
        default_dir = Path(args.path or f"artifacts/scaling_runs/{entry.get('job_id', label)}")
    else:
        label = args.identifier
        default_dir = Path(args.path or f"artifacts/scaling_runs/{args.identifier}")
    base_dir = default_dir.resolve()
    if not base_dir.exists():
        print(f"Run directory not found: {base_dir}", file=sys.stderr)
        sys.exit(1)
    csv_path = reporting.auto_locate_scaling_csv(base_dir)
    if not csv_path:
        print("scaling_metrics.csv not found in run directory", file=sys.stderr)
        sys.exit(1)
    rows = reporting.load_scaling_rows(csv_path)
    if not rows:
        print("No rows found in scaling metrics CSV", file=sys.stderr)
        sys.exit(1)
    ttft_csv = reporting.auto_locate_ttft_csv(base_dir)
    ttft_rows = reporting.load_ttft_rows(ttft_csv) if ttft_csv else None
    summary = reporting.build_summary(rows, ttft_rows=ttft_rows)
    label_for_output = args.output_label or label
    report_dir = Path(args.output_dir or "reports/scaling_runs")
    report_path = reporting.write_report(label_for_output, summary, report_dir)
    if args.update_plan:
        plan_path = Path(args.plan_path or "docs/SCALING_RUN_PLAN.md")
        docs_helper.append_status_entry(
            summary,
            run_label=label_for_output,
            plan_path=plan_path,
            note=args.note,
        )
        print(f"Report written to {report_path} and plan updated ({plan_path})")
    else:
        print(f"Report written to {report_path}")
