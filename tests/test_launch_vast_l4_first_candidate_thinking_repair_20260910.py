#!/usr/bin/env python3
"""Focused read-only checks for the retained 4xL4 adapter."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import launch_vast_l4_first_candidate_thinking_repair_20260910 as adapter


BUNDLE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm30_c16_l4_landlock_v2_20260913/bundle')
FROZEN_RUN_ID = 'opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4'


class L4AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frozen = adapter.validate_bundle(BUNDLE, expected_run_id=FROZEN_RUN_ID)
        cls.plan = adapter.make_plan(
            cls.frozen,
            adapter.args_parser().parse_args(
                [
                    "--dry-run",
                    "--bundle", str(BUNDLE),
                    "--frozen-run-id", FROZEN_RUN_ID,
                    "--server-max-num-seqs", "16",
                    "--allow-stale-budget-receipt",
                    "--allow-test-paths",
                ]
            ),
            adapter.validate_budget_receipt(
                adapter.DEFAULT_BUDGET_RECEIPT, max_age_seconds=None,
                required_compute_reserve=0.0,
            ),
        )

    def test_frozen_manifest_and_source_purity(self) -> None:
        before = cls_hashes(self.frozen.path)
        adapter.validate_bundle(self.frozen.path, expected_run_id=FROZEN_RUN_ID)
        after = cls_hashes(self.frozen.path)
        self.assertEqual(before, after)
        self.assertNotIn("SENTINEL_QUERY_LABEL", (self.frozen.path / "challenges.json").read_text())
        self.assertNotIn("SENTINEL_QUERY_LABEL", (self.frozen.path / "empty_baseline.json").read_text())

    def test_runtime_adaptation_preserves_solver_contract(self) -> None:
        command = self.plan["runner_command"]
        self.assertEqual(command[0], adapter.L4_PYTHON)
        self.assertIn("--context-size", command)
        self.assertEqual(command[command.index("--context-size") + 1], "65536")
        self.assertEqual(command[command.index("--output-limit") + 1], "32768")
        self.assertEqual(command[command.index("--concurrency") + 1], "16")
        self.assertEqual(command[command.index("--max-unmodified-solver-steps") + 1], "6")
        self.assertEqual(command[command.index("--no-write-rescue-timeout") + 1], "inf")
        self.assertEqual(command[command.index("--sandbox-network-mode") + 1], "landlock")
        self.assertIn("--landlock-rlm-bridge", command)
        self.assertNotIn("--proot-rlm-bridge", command)
        self.assertNotIn("--terminal-artifact-recovery", command)
        self.assertFalse(any("/lambda/nfs/" in value or "/home/ubuntu/.opencode" in value for value in command))
        self.assertFalse(any("SENTINEL_QUERY_LABEL" in value for value in command))
        self.assertFalse(self.plan["budget_semantics"]["matched_990_warm_run"])
        self.assertEqual(self.plan["budget_semantics"]["frozen_solver_cutoff_seconds"], 3600.0)

    def test_l4_server_profile_is_separate(self) -> None:
        server = self.plan["l4_runtime"]["server_command"]
        self.assertEqual(server[:3], [adapter.L4_VLLM, "serve", adapter.L4_MODEL])
        self.assertEqual(server[server.index("--tensor-parallel-size") + 1], "4")
        self.assertEqual(server[server.index("--max-model-len") + 1], "262144")
        self.assertIn("--no-enable-log-requests", server)
        self.assertIn("--speculative-config", server)
        self.assertEqual(self.plan["l4_runtime"]["solver_logic_source"],
                         "frozen COMMANDS.json; path/runtime adaptation only")
        c16 = adapter.l4_server_command(max_num_seqs=16)
        self.assertEqual(c16[c16.index("--max-num-seqs") + 1], "16")

    def test_rlm_transport_requires_staged_relay_before_gpu_start(self) -> None:
        with tempfile.TemporaryDirectory(prefix='l4-missing-relay-') as directory:
            frozen = replace(self.frozen, path=Path(directory))
            with self.assertRaisesRegex(adapter.AdapterError, 'relay module is not staged'):
                adapter.adapt_runner_argv(
                    frozen, remote_bundle='/workspace/test/bundle',
                    remote_root='/workspace/test',
                )
        remote = adapter.RemoteSession(
            'ssh8.vast.ai', 32590, Path('/unused/key'),
            '/workspace/test', Path('/unused/archive'),
        )
        commands = []
        remote.ssh = lambda script, timeout: (
            commands.append((script, timeout)) or adapter.CommandResult(0, 'LANDLOCK_RLM_READY_ABI=4')
        )
        self.assertEqual(remote.rlm_sandbox_preflight(10).returncode, 0)
        self.assertIn('landlock_abi_version', commands[0][0])
        self.assertIn('landlock_rlm_relay_20260908', commands[0][0])

    def test_ssh_readiness_refreshes_changed_vast_port(self) -> None:
        remote = adapter.RemoteSession(
            "ssh8.vast.ai", 40124, Path("/unused/key"),
            "/workspace/unused", Path("/unused/archive"),
        )
        attempts = []

        def fake_ssh(_script, timeout):
            attempts.append((remote.host, remote.port, timeout))
            if remote.port == 40124:
                return adapter.CommandResult(255, "Connection refused")
            return adapter.CommandResult(0, "SSH_READY=1")

        remote.ssh = fake_ssh
        with patch.object(adapter.time, "sleep", return_value=None):
            result = remote.wait_ssh(3.0, refresh_endpoint=lambda: ("ssh8.vast.ai", 32590))
        self.assertEqual(result.returncode, 0)
        self.assertEqual([entry[1] for entry in attempts], [40124, 32590])
        self.assertEqual(remote.port, 32590)

    def test_explicit_ssh_port_wins_over_stale_docker_mapping(self) -> None:
        instance = {
            "ssh_host": "ssh8.vast.ai", "ssh_port": 32590,
            "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40124"}]},
        }
        self.assertEqual(adapter.connection_of(instance), ("ssh8.vast.ai", 32590))

    def test_saved_runtime_receipts_are_present_and_bound(self) -> None:
        sources = adapter.validate_saved_l4_runtime_sources()
        self.assertEqual(sources["command_receipt"], str(adapter.L4_RUNTIME_COMMAND_RECEIPT))
        self.assertEqual(sources["source_doc"], str(adapter.L4_RUNTIME_SOURCE_DOC))
        self.assertEqual(sources["command_receipt_profile"]["max_model_len"], "65536")
        self.assertIn(adapter.L4_PROOT, sources["required_paths"])

    def test_identity_and_provider_mutation_guard(self) -> None:
        with self.assertRaises(adapter.AdapterError):
            adapter.require_identity({"id": adapter.TARGET_INSTANCE_ID, "label": "old-50166171"})
        valid = {
            "id": adapter.TARGET_INSTANCE_ID, "label": adapter.TARGET_LABEL,
            "gpu_name": "L4", "num_gpus": 4, "dph_base": 1.28,
            "actual_status": "exited", "cur_state": "stopped",
        }
        shape = adapter.validate_provider_shape(valid, max_compute_rate=1.28)
        self.assertEqual(shape["gpu_count"], 4)
        for field, value in (("gpu_name", "A100"), ("num_gpus", 2), ("dph_base", 1.29)):
            invalid = dict(valid)
            invalid[field] = value
            with self.assertRaises(adapter.AdapterError):
                adapter.validate_provider_shape(invalid, max_compute_rate=1.28)
        source = Path(adapter.__file__).read_text(encoding="utf-8")
        self.assertIn('self.request("PUT", {"state": state})', source)
        self.assertNotIn("self.request(\"DELETE\"", source)
        self.assertNotIn("vast_instance_guard.py", source)
        self.assertIn("start_tick", source)
        self.assertIn("preexisting_compute_ownership", source)
        self.assertIn("REMOTE_OBSERVATION_ERROR", source)

    def test_evidence_manifest_is_sha256sum_compatible(self) -> None:
        with tempfile.TemporaryDirectory(prefix="l4-adapter-manifest-") as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "nested" / "artifact.txt").write_text("preserve me\n")
            receipt = adapter.evidence_manifest(root)
            self.assertEqual(receipt["files"], 1)
            checked = subprocess.run(
                ["sha256sum", "-c", "--quiet", adapter.EVIDENCE_MANIFEST],
                cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, check=False,
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_unavailable_start_is_cancelled_instead_of_waiting(self) -> None:
        class UnavailableClient(adapter.VastClient):
            def __init__(self):
                self.calls = []
                self.transition_attempted = False

            def exact(self):
                return {"id": adapter.TARGET_INSTANCE_ID, "label": adapter.TARGET_LABEL}

            def request(self, method="GET", payload=None):
                self.calls.append((method, payload))
                if payload == {"state": "running"}:
                    return {"success": False, "error": "resources_unavailable"}
                return {"success": True}

        client = UnavailableClient()
        with self.assertRaisesRegex(adapter.AdapterError, "resources_unavailable"):
            client.transition("running")
        self.assertEqual(client.calls, [
            ("PUT", {"state": "running"}), ("PUT", {"state": "stopped"})])

    def test_actual_fallback_parser_accepts_runtime_flags(self) -> None:
        fallback = self.frozen.path / "scripts/run_nvarc_opencode_fallback.py"
        result = subprocess.run(
            [sys.executable, str(fallback), "--help"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--no-write-rescue-disable-thinking", result.stdout)
        self.assertIn("--max-unmodified-solver-steps", result.stdout)
        with self.assertRaisesRegex(adapter.AdapterError, "unsupported flags"):
            adapter.validate_runner_cli(fallback, ["--proot-rlm-bridge"])


def cls_hashes(root: Path) -> dict[str, str]:
    result = {}
    for relative in ("PLAN.json", "COMMANDS.json", "SHA256SUMS", "challenges.json", "empty_baseline.json"):
        result[relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    unittest.main()
