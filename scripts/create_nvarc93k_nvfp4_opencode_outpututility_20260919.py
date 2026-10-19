#!/usr/bin/env python3
"""Build the conditional NVARC + output-utility-routed OpenCode notebook."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

import create_nvarc93k_nvfp4_multitest_first_notebook as notebook_tools
import create_nvarc93k_nvfp4_opencode_quickconclusion_20260919 as quick
import create_opencode_kaggle_repair_20260918 as repair


ROOT = Path(__file__).resolve().parents[1]
SCREEN_RUNNER = (
    Path("/media/jcole75/8T/arc2026-runs")
    / "qwen27_selfassess_yesno8_outpututility_final30_seed34_20260919_v1_prepared"
    / "bundle/run_arc2_self_assess_votes_v1.py"
)
OUTPUT = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-outpututility-20260919.ipynb"
DIST = ROOT / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-outpututility-20260919"
DIST_OUTPUT = DIST / OUTPUT.name
SLUG = "jcole75/nvarc93k-nvfp4-opencode-outpututility-20260919"
RUN_ID = "nvarc93k_nvfp4_opencode_outpututility_20260919"


ROUTER_HELPER = r'''
def run_output_utility_router(bundle, challenges, task_ids):
    """Rank residual tasks without labels, failing open to the supplied order."""
    fallback = list(task_ids)
    screen_input = WORK / "router_challenges.json"
    screen_output = WORK / "router_screen"
    screen_log = WORK / "router_screen.log"
    screen_input.write_text(json.dumps({task_id: challenges[task_id] for task_id in task_ids}) + "\n")
    screen_deadline = min(
        now() + 1200.0,
        STARTED + MAX_SECONDS - ARCHIVE_RESERVE - 4200.0,
    )
    if screen_deadline <= now() + 30.0:
        STATE["router"] = {
            "status": "skipped_insufficient_shared_clock",
            "fallback_order": fallback,
            "query_labels_read": False,
        }
        write_json("ROUTER_RESULT.json", STATE["router"])
        return fallback
    command_argv = [
        sys.executable, "-u", str(bundle / "scripts/run_arc2_self_assess_votes_v1.py"),
        "--challenges", str(screen_input),
        "--output-dir", str(screen_output),
        "--base-url", f"http://127.0.0.1:{SERVER_PORT}",
        "--model", MODEL_ID,
        "--views", "identity,r90",
        "--samples-per-view", "4",
        "--concurrency", "16",
        "--temperature", "0.8",
        "--top-p", "0.95",
        "--seed", "20260934",
        "--request-timeout", str(max(30, int(screen_deadline - now()))),
        "--request-retries", "1",
    ]
    started = now()
    process = None
    try:
        with screen_log.open("w") as handle:
            process = subprocess.Popen(
                command_argv, stdout=handle, stderr=subprocess.STDOUT,
                text=True, start_new_session=True,
            )
            while process.poll() is None and now() < screen_deadline and not STOP_EVENT.is_set():
                STATE["router"] = {
                    "status": "running",
                    "pid": process.pid,
                    "started_unix": started,
                    "elapsed_seconds": now() - started,
                    "shared_clock_remaining_seconds": remaining(),
                    "query_labels_read": False,
                }
                write_json("ROUTER_PROGRESS.json", STATE["router"])
                time.sleep(min(5.0, max(0.1, screen_deadline - now())))
        if process.poll() is None:
            terminate_process(process)
        returncode = process.poll()
        summary_path = screen_output / "SUMMARY.json"
        if returncode != 0 or not summary_path.is_file():
            raise RuntimeError(f"router failed or timed out: returncode={returncode}")
        summary = json.loads(summary_path.read_text())
        rows = summary.get("tasks") if isinstance(summary, dict) else None
        if summary.get("status") != "COMPLETE" or not isinstance(rows, list):
            raise RuntimeError("router summary is incomplete")
        votes = {str(row.get("task_id")): row for row in rows if isinstance(row, dict)}
        if set(votes) != set(task_ids):
            raise RuntimeError("router task coverage differs from residual task set")
        if any(
            row.get("valid_votes") != 8 or not isinstance(row.get("yes_fraction"), (int, float))
            for row in votes.values()
        ):
            raise RuntimeError("router did not return eight valid votes per task")
        ranked = sorted(
            task_ids,
            key=lambda task_id: (
                -(float(votes[task_id]["yes_fraction"]) * len(challenges[task_id]["test"])),
                -float(votes[task_id]["yes_fraction"]),
                task_id,
            ),
        )
        exploration_count = min(3, max(0, len(ranked) - 13))
        exploration_pool = ranked[16:] if len(ranked) > 16 else ranked[13:]
        exploration = (
            random.Random(20260934).sample(exploration_pool, min(exploration_count, len(exploration_pool)))
            if exploration_pool else []
        )
        first_wave = ranked[: min(13, len(ranked))] + exploration
        order = first_wave + [task_id for task_id in ranked if task_id not in first_wave]
        STATE["router"] = {
            "status": "complete",
            "started_unix": started,
            "finished_unix": now(),
            "wall_seconds": now() - started,
            "screen_summary_sha256": digest(summary_path),
            "task_count": len(task_ids),
            "votes_per_task": 8,
            "utility": "yes_fraction_times_visible_test_count",
            "first_wave": first_wave,
            "exploration_tasks": exploration,
            "ordered_task_ids": order,
            "prompt_tokens": summary.get("prompt_tokens"),
            "completion_tokens": summary.get("completion_tokens"),
            "query_labels_read": False,
            "query_outputs_sent_to_model": False,
        }
        write_json("ROUTER_RESULT.json", STATE["router"])
        return order
    except BaseException as exc:
        if process is not None and process.poll() is None:
            terminate_process(process)
        STATE["router"] = {
            "status": "failed_open",
            "error": f"{type(exc).__name__}: {exc}",
            "fallback_order": fallback,
            "query_labels_read": False,
        }
        write_json("ROUTER_RESULT.json", STATE["router"])
        return fallback
'''.strip()


def _manifest(files: dict[str, bytes]) -> bytes:
    return "".join(
        f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
        for name, raw in sorted(files.items())
        if name != "SHA256SUMS"
    ).encode()


def build_notebook() -> dict:
    notebook = quick.build_notebook()
    source = notebook_tools._text(notebook["cells"][17])
    constants, _ = notebook_tools._literal_assignment(source, "CONSTANTS")
    files, modes = quick._unpack_bundle(constants["BUNDLE_B64"])
    files["scripts/run_arc2_self_assess_votes_v1.py"] = SCREEN_RUNNER.read_bytes()
    modes["scripts/run_arc2_self_assess_votes_v1.py"] = 0o755
    files["SHA256SUMS"] = _manifest(files)
    packed = repair.archive(files, modes)
    constants["BUNDLE_B64"] = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    metadata = constants["METADATA"]
    metadata.update(
        run_id=RUN_ID,
        opencode_policy="quick-conclusion-step6-outpututility-router",
        routing_policy="eight-vote-yes-fraction-times-visible-test-count",
        routing_views=["identity", "r90"],
        routing_samples_per_view=4,
        routing_votes_per_task=8,
        routing_concurrency=16,
        routing_seed=20260934,
        routing_exploration_first_wave=3,
        routing_fail_open="multi-test-first residual order",
        routing_query_labels_read=False,
        routing_query_outputs_sent_to_model=False,
        bundle_archive_sha256=hashlib.sha256(packed).hexdigest(),
        transport_manifest_sha256=hashlib.sha256(files["SHA256SUMS"]).hexdigest(),
    )
    source = quick._replace_constant(source, constants)
    source = repair.replace_once(source, "import os\n", "import os\nimport random\n")
    source = repair.replace_once(
        source,
        "def _restore_primary_if_needed(primary, challenges, slot_payload):",
        ROUTER_HELPER + "\n\n\ndef _restore_primary_if_needed(primary, challenges, slot_payload):",
    )
    anchor = (
        "        model_admission_request()\n"
        "        budget = max(1, int(phase_deadline - now()))\n"
    )
    replacement = (
        "        model_admission_request()\n"
        "        hole_ids = run_output_utility_router(bundle, challenges, hole_ids)\n"
        "        ordered_ids = hole_ids + [task_id for task_id in sorted(challenges) if task_id not in set(hole_ids)]\n"
        "        ordered_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ordered_ids}) + \"\\n\")\n"
        "        STATE[\"competition\"][\"selected_task_ids\"] = hole_ids\n"
        "        STATE[\"competition\"][\"task_order_policy\"] = (\n"
        "            \"eight-vote YES fraction times visible test count, with three seeded exploration slots; fail-open multi-test-first\"\n"
        "        )\n"
        "        STATE[\"competition\"][\"ordered_challenges_sha256\"] = digest(ordered_path)\n"
        "        write_json(\"COMPETITION_ROUTED_INPUT.json\", STATE[\"competition\"])\n"
        "        budget = max(1, int(phase_deadline - now()))\n"
    )
    source = repair.replace_once(source, anchor, replacement)
    compile(source, "<nvarc-opencode-outpututility>", "exec")
    notebook_tools._set_text(notebook["cells"][17], source)

    intro = notebook_tools._text(notebook["cells"][0])
    intro += (
        "\n\n## Conditional output-utility router\n\n"
        "After the shared Qwen server is ready, the notebook obtains eight strict YES/NO votes "
        "for each NVARC residual task from identity and rotated views. It ranks by YES fraction "
        "times the visible number of test inputs, reserves three first-wave slots for seeded "
        "exploration, and then runs the promoted step-6 OpenCode policy. Screening and solving "
        "share the one startup-to-publication clock. Any invalid or timed-out screen fails open "
        "to the validated multi-test-first residual order.\n"
    )
    notebook_tools._set_text(notebook["cells"][0], intro)
    notebook.setdefault("metadata", {})["arc2026_nvarc_opencode_outpututility"] = metadata.copy()
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    DIST.mkdir(parents=True, exist_ok=True)
    DIST_OUTPUT.write_text(payload)
    base_metadata_path = quick.DIST / "kernel-metadata.json"
    metadata = json.loads(base_metadata_path.read_text())
    metadata.update(
        id=SLUG,
        title="NVARC93K NVFP4 plus output-utility OpenCode 20260919",
        code_file=OUTPUT.name,
        machine_shape="NvidiaL4",
    )
    (DIST / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {OUTPUT} (sha256={hashlib.sha256(payload.encode()).hexdigest()})")


if __name__ == "__main__":
    main()
