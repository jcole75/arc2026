from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import stage_nvarc_opencode_kaggle_assets as stage  # noqa: E402


def test_numeric_version_is_not_lexicographic():
    assert stage._numeric_version("GLIBC_2.9", "GLIBC") == (2, 9)
    assert stage._numeric_version("GLIBCXX_3.4.30", "GLIBCXX") == (3, 4, 30)
    assert stage._numeric_version("OPENSSL_3.0.0", "GLIBC") is None


def test_abi_gate_rejects_newer_glibc(monkeypatch):
    monkeypatch.setattr(
        stage,
        "elf_abi_evidence",
        lambda _path: {
            "needed": ["libc.so.6"],
            "runpaths": [],
            "required_versions": ["GLIBC_2.38"],
        },
    )
    with pytest.raises(SystemExit, match=r"GLIBC_2\.38.*GLIBC_2\.35"):
        stage.verify_kaggle_l4_abi({"libbad.so": Path("/does/not/execute")})


def test_abi_gate_explicitly_rejects_incompatible_proot(monkeypatch):
    monkeypatch.setattr(
        stage,
        "elf_abi_evidence",
        lambda _path: {
            "needed": ["libc.so.6"],
            "runpaths": [],
            "required_versions": ["GLIBC_2.38"],
        },
    )
    with pytest.raises(
        SystemExit,
        match=r"proot requires GLIBC_2\.38; Kaggle L4 limit is GLIBC_2\.35",
    ):
        stage.verify_kaggle_l4_abi({"proot": Path("/old/current/proot")})


def test_abi_gate_records_target_contract(monkeypatch):
    monkeypatch.setattr(
        stage,
        "elf_abi_evidence",
        lambda _path: {
            "needed": ["libc.so.6", "libstdc++.so.6"],
            "runpaths": ["$ORIGIN"],
            "required_versions": ["GLIBC_2.35", "GLIBCXX_3.4.30", "CXXABI_1.3.13"],
        },
    )
    contract = stage.verify_kaggle_l4_abi({"llama-server": Path("/not/executed")})
    assert contract["verified"] is True
    assert contract["limits"]["GLIBC"] == "2.35"
    assert contract["assets"]["llama-server"]["runpaths"] == ["$ORIGIN"]
    assert contract["assets"]["llama-server"]["source"] == "/not/executed"


def test_runtime_abi_assets_include_every_staged_executable():
    assets = stage.runtime_abi_assets(
        llama_server=Path("/runtime/llama-server"),
        shared_libraries={"libllama.so.0": Path("/runtime/libllama.so.0")},
        opencode=Path("/runtime/opencode"),
        bwrap=Path("/runtime/bwrap"),
        proot=Path("/runtime/proot"),
    )

    assert set(assets) == {
        "llama-server",
        "libllama.so.0",
        "opencode",
        "bwrap",
        "proot",
    }


def test_real_system_elf_evidence_is_x86_64():
    true_path = Path(subprocess.check_output(["which", "true"], text=True).strip())
    evidence = stage.elf_abi_evidence(true_path)
    assert "libc.so.6" in evidence["needed"]
    assert any(name.startswith("GLIBC_") for name in evidence["required_versions"])
