import json
import socket
import threading
import time

import pytest

import src.modules.opencode_arc_runner as runner
from src.modules.opencode_arc_runner import LocalModelRelay


def start_upstream(listener, expected_requests):
    observed = []
    finished = threading.Event()

    def serve():
        try:
            for _ in range(expected_requests):
                connection, _ = listener.accept()
                with connection:
                    request, complete = LocalModelRelay._read_initial_http_request(connection)
                    assert complete is True
                    observed.append(request)
                    body = b"OK"
                    connection.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                        + body
                    )
        finally:
            listener.close()
            finished.set()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return observed, finished, thread


def make_listener():
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    return listener


def helper_request(relay, *, path="/v1/arc-rlm/chat/completions"):
    return request_with_body(
        relay,
        path=path,
        payload={
            "model": "helper",
            "messages": [{"role": "user", "content": "selected training context"}],
            "stream": True,
        },
    )


def request_with_body(relay, *, path, payload):
    body = json.dumps(payload).encode()
    raw = (
        f"POST {path} HTTP/1.1\r\nHost: local\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    assert relay.socket_path is not None
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(str(relay.socket_path))
        client.sendall(raw)
        chunks = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def test_rlm_relay_routes_only_helper_path_and_forces_helper_model(tmp_path):
    root_listener = make_listener()
    helper_listener = make_listener()
    root_observed, root_finished, root_thread = start_upstream(root_listener, 1)
    helper_observed, helper_finished, helper_thread = start_upstream(helper_listener, 2)
    root_url = f"http://127.0.0.1:{root_listener.getsockname()[1]}"
    helper_url = f"http://127.0.0.1:{helper_listener.getsockname()[1]}"

    with LocalModelRelay(
        root_url,
        helper_base_url=helper_url,
        helper_model_id="qwen35-9b",
        rlm_budget_path=tmp_path / "budget",
        rlm_deadline_unix=time.time() + 60,
    ) as relay:
        # A root-path request remains on the root upstream, even if its body
        # names the helper model.
        root_response = request_with_body(
            relay,
            path="/v1/chat/completions",
            payload={"model": "qwen35-9b", "messages": [], "stream": False},
        )
        # The helper path selects the helper upstream and overwrites a model
        # chosen by the mounted agent with the host-authorized helper model.
        helper_response = request_with_body(
            relay,
            path="/v1/arc-rlm/chat/completions",
            payload={"model": "qwen38-nvfp4", "messages": [], "stream": True},
        )
        helper_response_2 = request_with_body(
            relay,
            path="/v1/arc-rlm/chat/completions",
            payload={"model": "another-model", "messages": [], "stream": True},
        )
        helper_response_3 = request_with_body(
            relay,
            path="/v1/arc-rlm/chat/completions",
            payload={"model": "qwen38-nvfp4", "messages": [], "stream": True},
        )

    assert root_response.startswith(b"HTTP/1.1 200 OK")
    assert helper_response.startswith(b"HTTP/1.1 200 OK")
    assert helper_response_2.startswith(b"HTTP/1.1 200 OK")
    assert helper_response_3.startswith(b"HTTP/1.1 429 Too Many Requests")
    assert root_finished.wait(5)
    assert helper_finished.wait(5)
    root_thread.join(timeout=1)
    helper_thread.join(timeout=1)
    assert len(root_observed) == 1
    assert len(helper_observed) == 2

    root_header, root_body = root_observed[0].split(b"\r\n\r\n", 1)
    helper_header, helper_body = helper_observed[0].split(b"\r\n\r\n", 1)
    helper_header_2, helper_body_2 = helper_observed[1].split(b"\r\n\r\n", 1)
    assert root_header.startswith(b"POST /v1/chat/completions HTTP/1.1")
    assert helper_header.startswith(b"POST /v1/chat/completions HTTP/1.1")
    assert json.loads(root_body)["model"] == "qwen35-9b"
    assert json.loads(helper_body)["model"] == "qwen35-9b"
    assert helper_header_2.startswith(b"POST /v1/chat/completions HTTP/1.1")
    assert json.loads(helper_body_2)["model"] == "qwen35-9b"
    assert str(len(helper_body)).encode() in helper_header
    assert all(
        json.loads(request.split(b"\r\n\r\n", 1)[1])["model"] == "qwen35-9b"
        for request in helper_observed
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"helper_base_url": "http://127.0.0.1:1"}, "provided together"),
        ({"helper_model_id": "qwen35-9b"}, "provided together"),
        ({"helper_base_url": "http://192.0.2.1:1", "helper_model_id": "qwen35-9b"}, "loopback"),
        ({"helper_base_url": "http://127.0.0.1:1", "helper_model_id": ""}, "non-empty"),
    ],
)
def test_rlm_relay_validates_helper_route_pair_and_endpoint(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LocalModelRelay("http://127.0.0.1:1", **kwargs)


def test_run_agent_rejects_helper_route_without_host_relay(tmp_path):
    with pytest.raises(ValueError, match="helper route requires the isolated model relay"):
        runner.run_opencode_agent(
            tmp_path / "scratch",
            base_url="http://127.0.0.1:8123",
            model="llama.cpp/qwen38-nvfp4",
            timeout_s=1,
            opencode_bin="/bin/opencode",
            sandbox=False,
            bwrap_bin="/bin/bwrap",
            prompt="probe",
            rlm_helper_base_url="http://127.0.0.1:8999",
            rlm_helper_model_id="qwen35-9b",
        )


def test_run_agent_reads_protected_helper_route_config_for_isolated_relay(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "rlm_config.json").write_text(
        json.dumps(
            {
                "base_url": "http://127.0.0.1:8123",
                "model_id": "qwen38-nvfp4",
                "helper_base_url": "http://127.0.0.1:8999",
                "helper_model_id": "qwen35-9b",
            }
        )
    )
    captured = {}

    class FakeRelay:
        def __init__(self, base_url, **kwargs):
            captured["base_url"] = base_url
            captured.update(kwargs)
            self.directory = tmp_path / "relay"
            self.directory.mkdir()
            self.socket_path = self.directory / "model.sock"

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class FinishedProcess:
        pid = 987654

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(runner, "LocalModelRelay", FakeRelay)
    monkeypatch.setattr(runner, "build_opencode_sandbox_command", lambda **_kwargs: ["fake-opencode"])
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *_args, **_kwargs: FinishedProcess())

    runner.run_opencode_agent(
        scratch,
        base_url="http://127.0.0.1:8123",
        model="llama.cpp/qwen38-nvfp4",
        timeout_s=1,
        opencode_bin="/bin/opencode",
        sandbox=True,
        bwrap_bin="/bin/bwrap",
        prompt="probe",
        rlm_budget_path=tmp_path / "host" / "budget",
        rlm_deadline_unix=time.time() + 60,
    )

    assert captured["base_url"] == "http://127.0.0.1:8123"
    assert captured["helper_base_url"] == "http://127.0.0.1:8999"
    assert captured["helper_model_id"] == "qwen35-9b"


def test_rlm_relay_accepts_two_calls_rewrites_path_and_rejects_third(tmp_path):
    budget = tmp_path / "host-owned" / "rlm_call_budget"
    listener = make_listener()
    observed, finished, thread = start_upstream(listener, 2)
    base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"

    with LocalModelRelay(
        base_url,
        rlm_budget_path=budget,
        rlm_deadline_unix=time.time() + 60,
    ) as relay:
        first = helper_request(relay)
        second = helper_request(relay)
        third = helper_request(relay)

    assert first.startswith(b"HTTP/1.1 200 OK")
    assert second.startswith(b"HTTP/1.1 200 OK")
    assert third.startswith(b"HTTP/1.1 429 Too Many Requests")
    assert finished.wait(5)
    thread.join(timeout=1)
    assert len(observed) == 2
    assert all(
        request.startswith(b"POST /v1/chat/completions HTTP/1.1")
        for request in observed
    )
    assert all(b"/v1/arc-rlm/" not in request.split(b"\r\n", 1)[0] for request in observed)
    assert budget.read_text() == "2"


def test_rlm_relay_budget_persists_across_relay_recreation(tmp_path):
    budget = tmp_path / "host-owned" / "rlm_call_budget"
    for expected_count in (0, 1):
        listener = make_listener()
        observed, finished, thread = start_upstream(listener, 1)
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        with LocalModelRelay(
            base_url,
            rlm_budget_path=budget,
            rlm_deadline_unix=time.time() + 60,
        ) as relay:
            response = helper_request(relay)
        assert response.startswith(b"HTTP/1.1 200 OK")
        assert finished.wait(5)
        thread.join(timeout=1)
        assert len(observed) == 1
        assert budget.read_text() == str(expected_count + 1)

    listener = make_listener()
    # The third call must be refused before the relay attempts this upstream.
    base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    with LocalModelRelay(
        base_url,
        rlm_budget_path=budget,
        rlm_deadline_unix=time.time() + 60,
    ) as relay:
        response = helper_request(relay)
    listener.close()
    assert response.startswith(b"HTTP/1.1 429 Too Many Requests")
    assert budget.read_text() == "2"


def test_rlm_relay_refuses_helper_after_deadline_without_consuming_budget(tmp_path):
    budget = tmp_path / "host-owned" / "rlm_call_budget"
    listener = make_listener()
    observed, finished, thread = start_upstream(listener, 1)
    base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"

    with LocalModelRelay(
        base_url,
        rlm_budget_path=budget,
        rlm_deadline_unix=time.time() - 1,
    ) as relay:
        response = helper_request(relay)

    assert response.startswith(b"HTTP/1.1 429 Too Many Requests")
    assert not budget.exists()
    assert not finished.wait(0.2)
    listener.close()
    thread.join(timeout=1)
    assert observed == []
