from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_all_gh200_launchers_have_valid_shell_and_embedded_python() -> None:
    launchers = sorted((ROOT / "scripts").glob("run_gh200*.sh"))
    assert launchers

    shell_errors: list[str] = []
    python_errors: list[str] = []
    block_count = 0
    for launcher in launchers:
        shell = subprocess.run(
            ["bash", "-n", str(launcher)],
            check=False,
            capture_output=True,
            text=True,
        )
        if shell.returncode:
            shell_errors.append(f"{launcher}: {shell.stderr.strip()}")

        blocks = re.findall(
            r"<<'?(PY[A-Z0-9_]*)'?\n(.*?)\n\1",
            launcher.read_text(),
            flags=re.DOTALL,
        )
        block_count += len(blocks)
        for tag, body in blocks:
            try:
                compile(body, f"{launcher}:{tag}", "exec")
            except SyntaxError as error:
                python_errors.append(str(error))

    # Isolated experiment checkouts intentionally carry only the launchers
    # needed by their lineage.  Compile every discovered block without
    # requiring those checkouts to mirror the main tree's absolute count.
    assert block_count > 0
    assert not shell_errors, "\n".join(shell_errors)
    assert not python_errors, "\n".join(python_errors)
