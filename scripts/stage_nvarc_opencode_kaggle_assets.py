#!/usr/bin/env python3
"""Stage private Kaggle datasets for the NVARC/OpenCode L4x4 notebook."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import site
import stat
import subprocess
import sys
import tempfile
from typing import Any


DEFAULT_RUNTIME_DIR = Path("/media/jcole75/8T/kaggle-datasets/arc2026-qwen38-opencode-runtime")
DEFAULT_MODEL_DIR = Path("/media/jcole75/8T/kaggle-datasets/arc2026-qwen38-q4-k-xl")
DEFAULT_LLAMA_SERVER = Path(
    "/media/jcole75/8T/arc2026-builds/"
    "qwen38-runtime-v3-kaggle-compatible/cuda-12.8/llama-server"
)
DEFAULT_OPENCODE = Path.home() / ".opencode/bin/opencode"
DEFAULT_BWRAP = Path(
    "/media/jcole75/8T/arc2026-builds/bubblewrap-jammy-0.6.1/root/usr/bin/bwrap"
)
DEFAULT_PROOT = Path(
    "/media/jcole75/8T/arc2026-builds/proot-static-hardened-5.1.0/release/proot"
)
DEFAULT_PROOT_PATCH = Path(__file__).resolve().parent / "patches/proot-5.1.0-deny-foreign-proc.patch"
DEFAULT_GGUF = Path(
    "/media/jcole75/8T/arc2026-models/qwen38/Qwen3.8-27B-GGUF/"
    "Qwen3.8-27B-UD-Q4_K_XL.gguf"
)

KAGGLE_L4_ABI_LIMITS = {
    "GLIBC": (2, 35),
    "GLIBCXX": (3, 4, 30),
    "CXXABI": (1, 3, 13),
    "GCC": (3, 4),
}
VERSION_NAME_PATTERN = re.compile(
    r"\b(?:GLIBCXX|GLIBC|CXXABI|GCC)_[0-9.]+\b|\bOPENSSL_[0-9.]+\b|\bGLIBC_PRIVATE\b"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cuda_architectures(binary: Path) -> list[str]:
    command = shutil.which("cuobjdump")
    values = set()
    if command is not None:
        completed = subprocess.run(
            [command, "--list-elf", str(binary)],
            check=False,
            capture_output=True,
            text=True,
        )
        for line in completed.stdout.splitlines():
            marker = ".sm_"
            if marker in line:
                values.add("sm_" + line.split(marker, 1)[1].split(".", 1)[0])
    # Newer CUDA toolkits can emit PTX-only fatbins that an older local
    # cuobjdump cannot inspect.  The reproducible release bundle records the
    # configured virtual architectures in VERSION.txt; retain that provenance.
    version_path = binary.resolve().parent / "VERSION.txt"
    if version_path.is_file():
        for line in version_path.read_text(errors="replace").splitlines():
            if not line.startswith("Architectures:"):
                continue
            for item in line.split(":", 1)[1].strip().split(";"):
                number = item.strip().split("-", 1)[0]
                if number.isdigit():
                    values.add("compute_" + number)
    return sorted(values)


def local_shared_libraries(binary: Path) -> dict[str, Path]:
    """Return dynamic dependencies built beside the server binary."""
    binary_dir = binary.resolve().parent
    inherited = os.environ.get("LD_LIBRARY_PATH", "")
    completed = subprocess.run(
        ["ldd", str(binary)],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "LD_LIBRARY_PATH": str(binary_dir) + (":" + inherited if inherited else ""),
        },
    )
    libraries: dict[str, Path] = {}
    for raw_line in completed.stdout.splitlines():
        fields = raw_line.strip().split()
        if len(fields) < 3 or fields[1] != "=>":
            continue
        name, source = fields[0], Path(fields[2])
        if source.is_file() and source.resolve().parent == binary_dir:
            libraries[name] = source.resolve()
    return libraries


def local_nvidia_library_dirs() -> list[Path]:
    """Find wheel-provided CUDA libraries used by the Kaggle-style probe."""
    roots = {Path(sys.prefix) / "lib"}
    for value in site.getsitepackages():
        roots.add(Path(value))
    candidates = set()
    for root in roots:
        if root.name in {"site-packages", "dist-packages"}:
            patterns = ("nvidia/*/lib",)
        else:
            patterns = (
                "python*/site-packages/nvidia/*/lib",
                "python*/dist-packages/nvidia/*/lib",
            )
        for pattern in patterns:
            candidates.update(path for path in root.glob(pattern) if path.is_dir())
    return sorted(candidates)


def elf_abi_evidence(path: Path) -> dict[str, Any]:
    """Return target-ABI evidence from an ELF without executing it."""
    header = subprocess.run(
        ["readelf", "-hW", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if "Class:                             ELF64" not in header:
        raise SystemExit(f"Kaggle runtime asset is not ELF64: {path}")
    if "Machine:                           Advanced Micro Devices X86-64" not in header:
        raise SystemExit(f"Kaggle runtime asset is not x86-64: {path}")

    dynamic = subprocess.run(
        ["readelf", "-dW", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    versions = subprocess.run(
        ["readelf", "--version-info", "-W", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    needed = sorted(set(re.findall(r"\(NEEDED\).*?\[([^]]+)\]", dynamic)))
    runpaths = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^]]*)\]", dynamic)
    required_versions = sorted(set(VERSION_NAME_PATTERN.findall(versions)))
    return {
        "needed": needed,
        "runpaths": runpaths,
        "required_versions": required_versions,
    }


def _numeric_version(name: str, family: str) -> tuple[int, ...] | None:
    prefix = family + "_"
    if not name.startswith(prefix):
        return None
    value = name[len(prefix):]
    if not value or any(not field.isdigit() for field in value.split(".")):
        return None
    return tuple(int(field) for field in value.split("."))


def verify_kaggle_l4_abi(assets: dict[str, Path]) -> dict[str, Any]:
    """Fail closed when any staged ELF needs symbols newer than Kaggle L4."""
    evidence: dict[str, Any] = {}
    failures: list[str] = []
    for name, path in sorted(assets.items()):
        item = {"source": str(path), **elf_abi_evidence(path)}
        evidence[name] = item
        for version_name in item["required_versions"]:
            if version_name == "GLIBC_PRIVATE":
                failures.append(f"{name} requires forbidden GLIBC_PRIVATE")
                continue
            for family, limit in KAGGLE_L4_ABI_LIMITS.items():
                version = _numeric_version(version_name, family)
                if version is not None and version > limit:
                    failures.append(
                        f"{name} requires {version_name}; Kaggle L4 limit is "
                        f"{family}_{'.'.join(map(str, limit))}"
                    )
        unsupported_openssl = [
            version
            for version in item["required_versions"]
            if version.startswith("OPENSSL_") and version != "OPENSSL_3.0.0"
        ]
        for version in unsupported_openssl:
            failures.append(f"{name} requires unsupported {version}")
    if failures:
        raise SystemExit("Kaggle L4 ABI gate failed:\n" + "\n".join(failures))
    return {
        "verified": True,
        "target": "Kaggle NvidiaL4 image: glibc 2.35, libstdc++ GLIBCXX_3.4.30",
        "limits": {
            family: ".".join(map(str, version))
            for family, version in KAGGLE_L4_ABI_LIMITS.items()
        },
        "driver_library_exceptions": ["libcuda.so.1"],
        "assets": evidence,
    }


def runtime_abi_assets(
    *,
    llama_server: Path,
    shared_libraries: dict[str, Path],
    opencode: Path,
    bwrap: Path,
    proot: Path,
) -> dict[str, Path]:
    """Return every staged ELF that must start on the Kaggle L4 image.

    Keeping the executable tools in the same contract as llama.cpp prevents a
    host-newer helper (notably PRoot) from passing staging and failing only
    after the offline notebook has started.
    """
    return {
        "llama-server": llama_server,
        **shared_libraries,
        "opencode": opencode,
        "bwrap": bwrap,
        "proot": proot,
    }


def place_file(
    source: Path,
    destination: Path,
    *,
    hardlink: bool,
    replace: bool = False,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (
            destination.stat().st_size == source.stat().st_size
            and sha256(destination) == sha256(source)
        ):
            return
        if not replace:
            raise FileExistsError(
                f"refusing to replace mismatched asset without --replace-runtime: {destination}"
            )
    temporary = destination.with_name(destination.name + ".staging")
    temporary.unlink(missing_ok=True)
    if hardlink:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copy2(source, temporary)
    else:
        shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def write_dataset_metadata(root: Path, *, dataset_id: str, title: str) -> None:
    payload = {
        "title": title,
        "id": dataset_id,
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (root / "dataset-metadata.json").write_text(json.dumps(payload, indent=2) + "\n")


def verify_proot_hardening(proot: Path) -> dict[str, Any]:
    """Prove the staged PRoot cannot read a foreign process' open file."""
    with tempfile.TemporaryDirectory(prefix="arc-proot-hardening-") as temporary:
        base = Path(temporary)
        root = base / "root"
        workspace = base / "workspace"
        for relative in ("usr", "etc", "proc", "dev", "workspace"):
            (root / relative).mkdir(parents=True, exist_ok=True)
        for link, target in (
            ("bin", "usr/bin"),
            ("lib", "usr/lib"),
            ("lib64", "usr/lib64"),
            ("sbin", "usr/sbin"),
        ):
            (root / link).symlink_to(target)
        workspace.mkdir(exist_ok=True)
        canary = base / "foreign-secret.txt"
        canary.write_text("ARC_PROOT_FOREIGN_FD_CANARY\n")
        with canary.open("rb") as held:
            foreign_fd = f"/proc/{os.getpid()}/fd/{held.fileno()}"
            probe_source = (
                "from pathlib import Path\n"
                f"p=Path({foreign_fd!r})\n"
                "try:\n"
                " p.read_bytes()\n"
                "except PermissionError:\n"
                " print('FOREIGN_PROC_FD_BLOCKED=true')\n"
                "else:\n"
                " raise SystemExit('foreign proc fd was readable')\n"
                "assert Path('/workspace').is_dir()\n"
            )
            command = [
                str(proot), "-v", "-1", "-r", str(root),
                "-b", "/usr:/usr", "-b", "/etc:/etc", "-b", "/proc:/proc",
                "-b", f"{workspace}:/workspace", "-w", "/workspace",
                "/usr/bin/python3", "-c", probe_source,
            ]
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                env={"PATH": "/usr/bin:/bin", "PROOT_NO_SECCOMP": "1"},
            )
    if completed.returncode != 0 or "FOREIGN_PROC_FD_BLOCKED=true" not in completed.stdout:
        raise SystemExit(
            "PRoot foreign-proc hardening self-test failed:\n"
            + (completed.stdout + completed.stderr)[-4000:]
        )
    return {
        "foreign_proc_fd_blocked": True,
        "probe": "same-uid parent open fd returned EACCES inside minimal root",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    parser.add_argument("--opencode", type=Path, default=DEFAULT_OPENCODE)
    parser.add_argument("--bwrap", type=Path, default=DEFAULT_BWRAP)
    parser.add_argument("--proot", type=Path, default=DEFAULT_PROOT)
    parser.add_argument("--proot-patch", type=Path, default=DEFAULT_PROOT_PATCH)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--copy-model", action="store_true")
    parser.add_argument("--hardlink", action="store_true")
    parser.add_argument(
        "--replace-runtime",
        action="store_true",
        help="Atomically replace mismatched files in an existing staged runtime dataset.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    shared_libraries = local_shared_libraries(args.llama_server)
    cuda_library = shared_libraries.get("libggml-cuda.so.0")
    if cuda_library is None:
        raise SystemExit("llama-server does not resolve libggml-cuda.so.0 beside the binary")
    architectures = cuda_architectures(cuda_library)
    if not {"sm_89", "compute_89"}.intersection(architectures):
        raise SystemExit(
            f"llama-server is not an L4 SM89 build; embedded architectures={architectures}"
        )
    abi_assets = runtime_abi_assets(
        llama_server=args.llama_server,
        shared_libraries=shared_libraries,
        opencode=args.opencode,
        bwrap=args.bwrap,
        proot=args.proot,
    )
    runtime_abi_contract = verify_kaggle_l4_abi(abi_assets)

    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_assets = {
        "llama-server": args.llama_server,
        "opencode": args.opencode,
        "bwrap": args.bwrap,
        "proot": args.proot,
        "proot-foreign-proc-hardening.patch": args.proot_patch,
        **shared_libraries,
    }
    manifest: dict[str, Any] = {
        "format_version": 2,
        "cuda_architectures": architectures,
        # Retain the format-2 key consumed by the existing notebooks.  The
        # contract now covers all executable runtime assets, not only llama.
        "llama_abi_contract": runtime_abi_contract,
        "bubblewrap_build": (
            "Ubuntu Jammy 22.04 bubblewrap 0.6.1-1ubuntu0.1; "
            "requires at most GLIBC_2.34"
        ),
        "proot_build": {
            "upstream": "PRoot 5.1.0 source with the ARC foreign-proc hardening patch",
            "linkage": "fully static libc and talloc; no dynamic GLIBC requirements",
            "build_provenance": str(args.proot.resolve().parent.parent / "BUILD.md"),
            "hardening": (
                "deny /proc/<pid> paths for processes outside the current PRoot instance; "
                "prevents foreign fd/root procfs escape"
            ),
            "patch": "proot-foreign-proc-hardening.patch",
        },
        "assets": {},
    }
    manifest["proot_build"]["self_test"] = verify_proot_hardening(args.proot)
    version_path = args.llama_server.resolve().parent / "VERSION.txt"
    if version_path.is_file():
        manifest["build_metadata"] = version_path.read_text(errors="replace").strip()
    for name, source in runtime_assets.items():
        destination = args.runtime_dir / name
        place_file(
            source,
            destination,
            hardlink=args.hardlink,
            replace=args.replace_runtime,
        )
        if name != "proot-foreign-proc-hardening.patch":
            destination.chmod(
                destination.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            )
        manifest["assets"][name] = {
            "bytes": destination.stat().st_size,
            "sha256": sha256(destination),
            "source": str(source),
        }
    write_dataset_metadata(
        args.runtime_dir,
        dataset_id="jcole75/arc2026-qwen38-opencode-runtime",
        title="ARC2026 Qwen3.8 OpenCode L4 Runtime",
    )
    staged_server = args.runtime_dir / "llama-server"
    inherited_library_path = os.environ.get("LD_LIBRARY_PATH", "")
    probe_library_path = ":".join(
        [
            str(args.runtime_dir),
            *(str(path) for path in local_nvidia_library_dirs()),
            inherited_library_path,
        ]
    ).rstrip(":")
    staged_check = subprocess.run(
        [str(staged_server), "--version"],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "LD_LIBRARY_PATH": probe_library_path,
        },
    )
    if staged_check.returncode != 0:
        raise SystemExit(
            "staged llama-server failed its dynamic-library self-test:\n"
            + (staged_check.stdout + staged_check.stderr)[-4000:]
        )

    manifest_path = args.runtime_dir / "runtime-manifest.json"
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".staging")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary_manifest, manifest_path)

    if args.copy_model:
        args.model_dir.mkdir(parents=True, exist_ok=True)
        destination = args.model_dir / "Qwen3.8-27B-UD-Q4_K_XL.gguf"
        place_file(args.gguf, destination, hardlink=args.hardlink)
        model_manifest = {
            "format_version": 1,
            "model": destination.name,
            "bytes": destination.stat().st_size,
            "sha256": sha256(destination),
            "source": str(args.gguf),
        }
        write_dataset_metadata(
            args.model_dir,
            dataset_id="jcole75/arc2026-qwen38-q4-k-xl",
            title="Qwen3.8 27B UD Q4 K XL",
        )
        (args.model_dir / "model-manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\n")

    print("Staged runtime dataset:", args.runtime_dir)
    print("CUDA architectures:", architectures)
    if args.copy_model:
        print("Staged model dataset:", args.model_dir)
    else:
        print("Model staging skipped; pass --copy-model after runtime smoke validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
