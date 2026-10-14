"""Exercise C17's real shell claim predicates without starting the GPU job."""

import os
from pathlib import Path
import re
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/memhole/gh200_queue/q22z_low_answer_repair.sh"


@pytest.mark.parametrize(
    "line,claimed",
    [
        ("- 2026-10-13 19:45 ARC-3: CLAIMS GPU", True),
        ("- 2026-10-13 19:45:00 CDT ARC-3: CLAIMS GPU", True),
        ("- 2026-10-13T19:45:00-05:00 ARC-3: CLAIMS GPU", True),
        ("ARC-3: CLAIMS GPU", True),
        ("- 2026-10-13 19:45 ARC-2: note 'ARC-3: CLAIMS GPU'", False),
    ],
)
def test_actual_shell_claim_predicate(tmp_path, line, claimed):
    schedule = tmp_path / "schedule.md"
    schedule.write_text(line + "\n")
    function = re.search(r"^claimed\(\) \{.*\}$", SCRIPT.read_text(), re.M).group()
    proc = subprocess.run(
        ["bash", "-c", function + "\nclaimed"],
        env={**os.environ, "SCHED": str(schedule)},
        capture_output=True,
        timeout=5,
    )
    assert (proc.returncode == 0) is claimed


def test_any_new_claim_line_is_detected_even_with_nonstandard_prefix(tmp_path):
    schedule = tmp_path / "schedule.md"
    schedule.write_text("old ARC-2 note quotes 'ARC-3: CLAIMS GPU'\n")
    function = re.search(r"^new_claimed\(\) \{.*\}$", SCRIPT.read_text(), re.M).group()
    env = {**os.environ, "SCHED": str(schedule), "CLAIM_COUNT": "1"}
    assert subprocess.run(["bash", "-c", function + "\nnew_claimed"], env=env, timeout=5).returncode == 1
    with schedule.open("a") as stream:
        stream.write("owner update [now]: ARC-3: CLAIMS GPU\n")
    assert subprocess.run(["bash", "-c", function + "\nnew_claimed"], env=env, timeout=5).returncode == 0
