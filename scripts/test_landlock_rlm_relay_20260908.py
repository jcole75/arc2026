"""CPU and Landlock contract tests for the opt-in RLM relay bridge."""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
from urllib.parse import urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modules.landlock_rlm_relay_20260908 import LandlockRLMRelayBridge  # noqa: E402
import src.modules.opencode_arc_runner as runner  # noqa: E402
from src.modules.opencode_arc_runner import LocalModelRelay, run_opencode_agent  # noqa: E402


class _UpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self.server.requests.append((self.command, self.path, body))  # type: ignore[attr-defined]
        response = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


class _Upstream(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _UpstreamHandler)
        self.requests: list[tuple[str, str, bytes]] = []
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    def __enter__(self) -> _Upstream:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=5)


def _request(relay_url: str, path: str, *, body: bytes = b"{}") -> tuple[int, bytes]:
    parsed = urlsplit(relay_url)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_bridge_preserves_local_model_relay_policy_and_budget(tmp_path):
    with (
        _Upstream() as upstream,
        LocalModelRelay(
            f"http://127.0.0.1:{upstream.server_address[1]}",
            rlm_budget_path=tmp_path / "controller" / "helper-count",
            rlm_deadline_unix=10**12,
        ) as model_relay,
    ):
        assert model_relay.socket_path is not None
        with LandlockRLMRelayBridge(model_relay.socket_path) as bridge:
            root_status, _ = _request(bridge.relay_url, "/v1/chat/completions")
            helper_statuses = [_request(bridge.relay_url, "/v1/arc-rlm/chat/completions")[0] for _ in range(3)]
        assert root_status == 200
        assert helper_statuses == [200, 200, 429]
    assert (tmp_path / "controller" / "helper-count").read_text(encoding="ascii") == "2"
    assert [path for _method, path, _body in upstream.requests] == ["/v1/chat/completions"] * 3


def test_bridge_preserves_existing_seed_rewrite(monkeypatch, tmp_path):
    monkeypatch.setenv("ARC_OPENCODE_SAMPLING_SEED", "73")
    payload = {"messages": [{"role": "user", "content": "training-only"}]}
    with (
        _Upstream() as upstream,
        LocalModelRelay(
            f"http://127.0.0.1:{upstream.server_address[1]}",
            rlm_budget_path=tmp_path / "budget",
            rlm_deadline_unix=10**12,
        ) as model_relay,
    ):
        assert model_relay.socket_path is not None
        with LandlockRLMRelayBridge(model_relay.socket_path) as bridge:
            assert (
                _request(
                    bridge.relay_url,
                    "/v1/chat/completions",
                    body=json.dumps(payload).encode(),
                )[0]
                == 200
            )
    forwarded = json.loads(upstream.requests[0][2])
    assert forwarded["seed"] == 73
    assert forwarded["messages"] == payload["messages"]


def test_landlock_runner_bridge_routes_rlm_and_restores_config(monkeypatch, tmp_path):
    monkeypatch.setenv("ARC_OPENCODE_SAMPLING_SEED", "73")
    scratch = tmp_path / "workspace"
    scratch.mkdir()
    fake = tmp_path / "fake-opencode"
    budget = tmp_path / "controller" / "budget"
    original_opencode = {
        "model": "llama.cpp/fake",
        "provider": {
            "llama.cpp": {
                "options": {"baseURL": "PLACEHOLDER"},
                "models": {"fake": {"name": "fake"}},
            }
        },
        "permission": {"*": "allow"},
    }
    original_rlm = {"base_url": "PLACEHOLDER", "model_id": "fake", "deadline_unix": 10**12}
    opencode_bytes = (json.dumps(original_opencode, indent=2) + "\n").encode()
    rlm_bytes = (json.dumps(original_rlm, indent=2) + "\n").encode()
    (scratch / "opencode.json").write_text(json.dumps(original_opencode, indent=2) + "\n", encoding="utf-8")
    (scratch / "rlm_config.json").write_bytes(rlm_bytes)
    fake.write_text(
        "\n".join(
            [
                "#!/usr/bin/python3",
                "import http.client, json",
                "from pathlib import Path",
                "from urllib.parse import urlsplit",
                "workspace = Path.cwd()",
                "opencode = json.loads((workspace / 'opencode.json').read_text())",
                "rlm = json.loads((workspace / 'rlm_config.json').read_text())",
                "root_base = opencode['provider']['llama.cpp']['options']['baseURL'][:-3]",
                "helper_base = rlm['base_url']",
                "def post(base, path):",
                "    parsed = urlsplit(base)",
                "    c = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)",
                "    try:",
                "        c.request('POST', path, body=b'{\"messages\":[]}', "
                "headers={'Content-Type':'application/json'})",
                "        response = c.getresponse(); response.read(); return response.status",
                "    finally:",
                "        c.close()",
                "result = {",
                "    'root': post(root_base, '/v1/chat/completions'),",
                "    'helper': post(helper_base, '/v1/arc-rlm/chat/completions'),",
                "}",
                "try:",
                "    direct = http.client.HTTPConnection('127.0.0.1', int(" + str(0) + "), timeout=1)",
                "    direct.connect(); result['direct_upstream'] = 'allowed'",
                "except OSError:",
                "    result['direct_upstream'] = 'denied'",
                "try:",
                "    Path(" + repr(str(budget)) + ").read_text()",
                "    result['budget_read'] = 'allowed'",
                "except OSError:",
                "    result['budget_read'] = 'denied'",
                "(workspace / 'bridge-smoke.json').write_text(json.dumps(result))",
                "print(json.dumps({'type':'text','text':'bridge smoke complete'}))",
            ]
        ),
        encoding="utf-8",
    )
    fake.chmod(0o755)
    with _Upstream() as upstream:
        # Replace the intentionally invalid direct port in the script before
        # launch; the child must still be denied by Landlock.
        fake.write_text(fake.read_text().replace("int(0)", f"int({upstream.server_address[1]})"), encoding="utf-8")
        result, _content, _trace = run_opencode_agent(
            scratch,
            base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
            model="llama.cpp/fake",
            timeout_s=20,
            opencode_bin=str(fake),
            sandbox=True,
            bwrap_bin="/usr/bin/bwrap",
            prompt="training-only bridge smoke",
            sandbox_network_mode="landlock",
            landlock_rlm_bridge=True,
            rlm_budget_path=budget,
            rlm_deadline_unix=10**12,
        )
    smoke = json.loads((scratch / "bridge-smoke.json").read_text())
    assert result["returncode"] == 0
    assert result["landlock_rlm_bridge"] is True
    assert isinstance(result["landlock_relay_port"], int)
    assert smoke == {"budget_read": "denied", "direct_upstream": "denied", "helper": 200, "root": 200}
    assert budget.read_text(encoding="ascii") == "1"
    assert (scratch / "opencode.json").read_bytes() == opencode_bytes
    assert (scratch / "rlm_config.json").read_bytes() == rlm_bytes
    assert len(upstream.requests) == 2
    assert all(path == "/v1/chat/completions" for _method, path, _body in upstream.requests)
    assert all(json.loads(body)["seed"] == 73 for _method, _path, body in upstream.requests)


def _write_bridge_configs(scratch: Path) -> tuple[bytes, bytes]:
    opencode = {
        "provider": {"llama.cpp": {"options": {"baseURL": "http://127.0.0.1:8000/v1"}}}
    }
    rlm = {"base_url": "http://127.0.0.1:8000", "model_id": "fake"}
    opencode_bytes = (json.dumps(opencode, indent=2) + "\n").encode()
    rlm_bytes = (json.dumps(rlm, indent=2) + "\n").encode()
    (scratch / "opencode.json").write_bytes(opencode_bytes)
    (scratch / "rlm_config.json").write_bytes(rlm_bytes)
    return opencode_bytes, rlm_bytes


def test_landlock_config_audit_preserves_mutation_evidence(tmp_path):
    scratch = tmp_path / "workspace"
    (scratch / ".sandbox").mkdir(parents=True)
    original, _ = _write_bridge_configs(scratch)
    with pytest.raises(RuntimeError, match="configuration mutation"), runner._temporary_landlock_relay_configs(
        scratch, "http://127.0.0.1:9000"
    ):
        (scratch / "opencode.json").write_text('{"agent":"changed"}\n', encoding="utf-8")
    assert (scratch / "opencode.json").read_bytes() == original
    audit = json.loads((scratch / ".sandbox/landlock_config_audit.json").read_text())
    assert audit["status"] == "violation"
    evidence = Path(audit["files"][0]["evidence_path"])
    assert evidence.read_text(encoding="utf-8") == '{"agent":"changed"}\n'


def test_landlock_config_audit_rejects_symlink_replacement(tmp_path):
    scratch = tmp_path / "workspace"
    (scratch / ".sandbox").mkdir(parents=True)
    original, _ = _write_bridge_configs(scratch)
    secret = tmp_path / "secret"
    secret.write_text("host-only", encoding="utf-8")
    with pytest.raises(RuntimeError, match="configuration mutation"), runner._temporary_landlock_relay_configs(
        scratch, "http://127.0.0.1:9000"
    ):
        (scratch / "opencode.json").unlink()
        (scratch / "opencode.json").symlink_to(secret)
    assert (scratch / "opencode.json").read_bytes() == original
    assert secret.read_text(encoding="utf-8") == "host-only"
    audit = json.loads((scratch / ".sandbox/landlock_config_audit.json").read_text())
    assert audit["status"] == "violation"
    assert audit["files"][0]["current_is_regular"] is False


def test_landlock_bridge_requires_abi4(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "landlock_abi_version", lambda: 3)
    with pytest.raises(RuntimeError, match="ABI 4"):
        run_opencode_agent(
            tmp_path,
            base_url="http://127.0.0.1:8000",
            model="llama.cpp/fake",
            timeout_s=1,
            opencode_bin="/bin/true",
            sandbox=True,
            bwrap_bin="/usr/bin/bwrap",
            prompt="probe",
            sandbox_network_mode="landlock",
            landlock_rlm_bridge=True,
        )


def test_proot_bridge_is_explicit_and_hardens_before_relay_projection(monkeypatch, tmp_path):
    """PRoot uses the host relay only after its permission map is hardened.

    The command builder is replaced with a local no-op so this stays a CPU
    contract test on hosts without PRoot.  The runner still constructs the
    guest ``/workspace`` command, and the bridge config is restored after the
    child exits.
    """
    scratch = tmp_path / "workspace"
    scratch.mkdir()
    original_opencode = {
        "provider": {"llama.cpp": {"options": {"baseURL": "PLACEHOLDER"}}},
        "permission": {"bash": "allow", "read": "allow"},
    }
    original_rlm = {"base_url": "PLACEHOLDER", "model_id": "fake", "deadline_unix": 10**12}
    opencode_bytes = (json.dumps(original_opencode, indent=2) + "\n").encode()
    rlm_bytes = (json.dumps(original_rlm, indent=2) + "\n").encode()
    (scratch / "opencode.json").write_bytes(opencode_bytes)
    (scratch / "rlm_config.json").write_bytes(rlm_bytes)
    budget = tmp_path / "controller" / "budget"
    events: list[tuple[str, object]] = []
    original_enforce = runner.enforce_proot_agent_permissions

    def record_enforce(path: Path, **kwargs):
        config = json.loads((path / "opencode.json").read_text(encoding="utf-8"))
        events.append(("enforce", config["provider"]["llama.cpp"]["options"]["baseURL"], config["permission"]))
        return original_enforce(path, **kwargs)

    def fake_builder(**kwargs):
        command = kwargs["command"]
        config = json.loads((scratch / "opencode.json").read_text(encoding="utf-8"))
        events.append(("build", config["provider"]["llama.cpp"]["options"]["baseURL"], config["permission"]))
        assert command[0] == "/opt/opencode"
        assert command[command.index("--dir") + 1] == "/workspace"
        child = """
import http.client, json
from pathlib import Path
from urllib.parse import urlsplit
workspace = Path.cwd()
opencode = json.loads((workspace / 'opencode.json').read_text())
rlm = json.loads((workspace / 'rlm_config.json').read_text())
root_base = opencode['provider']['llama.cpp']['options']['baseURL'][:-3]
def post(base, path):
    parsed = urlsplit(base)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        connection.request('POST', path, body=b'{"messages":[]}', headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        response.read()
        return response.status
    finally:
        connection.close()
(workspace / 'bridge-smoke.json').write_text(json.dumps({
    'root': post(root_base, '/v1/chat/completions'),
    'helper': post(rlm['base_url'], '/v1/arc-rlm/chat/completions'),
}))
print(json.dumps({'type': 'text', 'text': 'bridge smoke complete'}))
"""
        return [sys.executable, "-c", child]

    monkeypatch.setattr(runner, "enforce_proot_agent_permissions", record_enforce)
    monkeypatch.setattr(runner, "build_proot_sandbox_command", fake_builder)
    monkeypatch.setattr(runner, "landlock_abi_version", lambda: 0)
    with _Upstream() as upstream:
        result, _content, _trace = run_opencode_agent(
            scratch,
            base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
            model="llama.cpp/fake",
            timeout_s=10,
            opencode_bin="/opt/opencode",
            sandbox=True,
            bwrap_bin="/usr/bin/bwrap",
            prompt="training-only bridge smoke",
            sandbox_network_mode="proot",
            proot_allow_bash=True,
            proot_native_tools_verified=False,
            proot_rlm_bridge=True,
            rlm_budget_path=budget,
            rlm_deadline_unix=10**12,
        )
        assert [path for _method, path, _body in upstream.requests] == [
            "/v1/chat/completions",
            "/v1/chat/completions",
        ]
    assert json.loads((scratch / "bridge-smoke.json").read_text()) == {"helper": 200, "root": 200}
    assert result["returncode"] == 0
    assert result["proot_rlm_bridge"] is True
    assert result["landlock_rlm_bridge"] is False
    assert isinstance(result["rlm_bridge_port"], int)
    assert [event[0] for event in events] == ["enforce", "build"]
    assert events[0][1] == "PLACEHOLDER"
    assert events[0][2]["bash"] == "allow"
    assert events[0][2]["read"] == "allow"
    assert str(events[1][1]).startswith("http://127.0.0.1:")
    assert events[1][2]["bash"] == "allow"
    assert events[1][2]["read"] == "deny"
    restored_opencode = json.loads((scratch / "opencode.json").read_text(encoding="utf-8"))
    assert restored_opencode["provider"] == original_opencode["provider"]
    assert restored_opencode["permission"]["bash"] == "allow"
    # Native read remains denied until the exact runtime's native-tools probe
    # has passed; this hardening is intentionally outside the temporary relay
    # projection and therefore persists after cleanup.
    assert restored_opencode["permission"]["read"] == "deny"
    assert (scratch / "rlm_config.json").read_bytes() == rlm_bytes


def test_proot_bridge_requires_hardened_shell_opt_in(tmp_path):
    with pytest.raises(ValueError, match="proot_allow_bash"):
        run_opencode_agent(
            tmp_path,
            base_url="http://127.0.0.1:8123",
            model="llama.cpp/fake",
            timeout_s=1,
            opencode_bin="/opt/opencode",
            sandbox=True,
            bwrap_bin="/usr/bin/bwrap",
            prompt="probe",
            sandbox_network_mode="proot",
            proot_rlm_bridge=True,
        )


def test_bridge_forwards_first_stream_event_before_upstream_closes(tmp_path):
    socket_path = tmp_path / "model.sock"
    upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    upstream.bind(str(socket_path))
    upstream.listen(1)
    first_event_sent = threading.Event()
    release_second_event = threading.Event()

    def serve() -> None:
        client, _ = upstream.accept()
        try:
            request = bytearray()
            while b"\r\n\r\n" not in request:
                request.extend(client.recv(65536))
            client.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: first\n\n"
            )
            first_event_sent.set()
            assert release_second_event.wait(5)
            client.sendall(b"data: second\n\n")
        finally:
            client.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        with LandlockRLMRelayBridge(socket_path) as bridge:
            parsed = urlsplit(bridge.relay_url)
            client = socket.create_connection((parsed.hostname, parsed.port), timeout=5)
            client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
            assert first_event_sent.wait(5)
            received = bytearray()
            while b"data: first\n\n" not in received:
                received.extend(client.recv(65536))
            assert b"data: second\n\n" not in received
            release_second_event.set()
            while b"data: second\n\n" not in received:
                received.extend(client.recv(65536))
            client.close()
    finally:
        release_second_event.set()
        upstream.close()
        thread.join(timeout=5)


def test_landlock_process_can_only_reach_bridge(tmp_path):
    """Exercise the actual filesystem/port guard when this kernel exposes it."""
    from src.modules.opencode_arc_runner import build_landlock_sandbox_command, landlock_abi_version

    if landlock_abi_version() < 1:
        pytest.skip("Landlock is unavailable")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host-only", encoding="utf-8")
    with (
        _Upstream() as upstream,
        LocalModelRelay(
            f"http://127.0.0.1:{upstream.server_address[1]}",
            rlm_budget_path=tmp_path / "controller-budget",
            rlm_deadline_unix=10**12,
        ) as model_relay,
    ):
        assert model_relay.socket_path is not None
        with LandlockRLMRelayBridge(model_relay.socket_path) as bridge:
            child = scratch / "probe.py"
            child.write_text(
                "\n".join(
                    [
                        "import http.client, json",
                        "from pathlib import Path",
                        "from urllib.parse import urlsplit",
                        f"relay = urlsplit({bridge.relay_url!r})",
                        f"upstream_port = {upstream.server_address[1]!r}",
                        f"outside = Path({str(outside)!r})",
                        "def call(path):",
                        "    c = http.client.HTTPConnection(relay.hostname, relay.port, timeout=5)",
                        "    try:",
                        "        c.request('POST', path, body=b'{}', headers={'Content-Type': 'application/json'})",
                        "        r = c.getresponse(); data = r.read(); return r.status, data.decode()",
                        "    finally:",
                        "        c.close()",
                        "result = {",
                        "    'root': call('/v1/chat/completions')[0],",
                        "    'helper': call('/v1/arc-rlm/chat/completions')[0],",
                        "}",
                        "try:",
                        "    http.client.HTTPConnection('127.0.0.1', upstream_port, timeout=1).connect()",
                        "    result['direct_upstream'] = 'allowed'",
                        "except OSError:",
                        "    result['direct_upstream'] = 'denied'",
                        "try:",
                        "    outside.read_text()",
                        "    result['outside_read'] = 'allowed'",
                        "except OSError:",
                        "    result['outside_read'] = 'denied'",
                        "Path('landlock-marker').write_text('ok')",
                        "print(json.dumps(result, sort_keys=True))",
                    ]
                ),
                encoding="utf-8",
            )
            command = build_landlock_sandbox_command(
                scratch_dir=scratch,
                command=["/usr/bin/python3", str(child)],
                allow_connect_ports=(bridge.port,),
            )
            completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
            assert completed.returncode == 0, completed.stderr
            result = json.loads(completed.stdout.strip())
            assert result == {
                "direct_upstream": "denied",
                "helper": 200,
                "outside_read": "denied",
                "root": 200,
            }
            assert (scratch / "landlock-marker").read_text(encoding="utf-8") == "ok"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
