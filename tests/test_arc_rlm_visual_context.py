import json
import socket
import sys
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from arc_rlm_visual_context import IMAGE_MARKER, load_visual_context, prepare_visual_context
from src.modules.opencode_arc_runner import LocalModelRelay, rewrite_chat_completions_http_request


TASK = {"train": [{"input": [[0, 1]], "output": [[1, 0]]}], "test": [{"input": [[2, 3]]}]}


def request_bytes(payload, path="/v1/chat/completions"):
    body = json.dumps(payload).encode()
    return (f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)


def test_visual_manifest_rejects_labels_and_detects_changed_pixels(tmp_path):
    labeled = {**TASK, "test": [{"input": [[2, 3]], "output": [[3, 2]]}]}
    with pytest.raises(ValueError, match="query labels"):
        prepare_visual_context(labeled, tmp_path)
    assert not list(tmp_path.iterdir())
    receipt = prepare_visual_context(TASK, tmp_path)
    context = load_visual_context(receipt)
    assert len(context["sha256"]) == 3
    manifest = json.loads(Path(receipt["manifest_path"]).read_text())
    assert [(p["split"], p["boards"][0]["role"]) for p in manifest["panels"]] == [
        ("train", "input"), ("train", "output"), ("test", "input")]
    (Path(receipt["manifest_path"]).parent / manifest["panels"][0]["name"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_visual_context(receipt)


def test_root_images_stay_with_task_message_across_tool_turns(tmp_path):
    context = load_visual_context(prepare_visual_context(TASK, tmp_path))
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": [{"type": "text", "text": "Task " + IMAGE_MARKER}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Training inspection"},
    ]
    raw, event = rewrite_chat_completions_http_request(request_bytes({"messages": messages}),
        threshold_chars=0, tail_chars=0, sampling_seed=73, prompt_image_context=context)
    headers, body = raw.split(b"\r\n\r\n", 1)
    payload = json.loads(body)
    assert f"Content-Length: {len(body)}".encode() in headers
    assert payload["seed"] == 73
    assert sum(part["type"] == "image_url" for part in payload["messages"][1]["content"]) == 3
    assert payload["messages"][2:] == messages[2:]
    assert event["root_images_attached"] == 3
    assert event["root_image_sha256"] == context["sha256"]
    assert messages[1]["content"] == [{"type": "text", "text": "Task " + IMAGE_MARKER}]


def test_images_survive_native_compaction_removing_original_prompt(tmp_path):
    context = load_visual_context(prepare_visual_context(TASK, tmp_path))
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "What did we do so far?"},
        {"role": "assistant", "content": "Working summary with no original task marker."},
        {"role": "user", "content": "Continue from the summary."},
    ]
    raw, event = rewrite_chat_completions_http_request(
        request_bytes({"messages": messages}), threshold_chars=0, tail_chars=0,
        prompt_image_context=context)
    headers, body = raw.split(b"\r\n\r\n", 1)
    result = json.loads(body)["messages"]
    assert f"Content-Length: {len(body)}".encode() in headers
    assert result[0] == messages[0]
    assert result[2:] == messages[2:]
    assert result[1]["content"][0]["text"] == messages[1]["content"]
    assert sum(p["type"] == "image_url" for p in result[1]["content"]) == 3
    assert event["root_images_restored_after_summary"] is True
    assert event["root_image_sha256"] == context["sha256"]
    assert isinstance(messages[1]["content"], str)


@pytest.mark.parametrize("root_text", [IMAGE_MARKER, "Continue from the compacted summary."])
def test_visual_root_relay_never_adds_query_pixels_to_helper(tmp_path, root_text):
    context = load_visual_context(prepare_visual_context(TASK, tmp_path))
    observed = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            observed.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with LocalModelRelay(f"http://127.0.0.1:{server.server_port}", prompt_image_context=context,
                             rlm_budget_path=tmp_path / "budget", rlm_deadline_unix=time.time() + 30,
                             context_compaction_log=tmp_path / "relay.jsonl") as relay:
            for path in ("/v1/chat/completions", "/v1/arc-rlm/chat/completions"):
                # Even a helper request containing the marker must not gain root images.
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(5)
                    client.connect(str(relay.socket_path))
                    client.sendall(request_bytes({"messages": [{"role": "user", "content": root_text}]}, path))
                    response = b""
                    while chunk := client.recv(65536):
                        response += chunk
                    assert response.startswith(b"HTTP/1.0 200")
        assert len(observed) == 2
        assert sum(part["type"] == "image_url" for part in observed[0]["messages"][0]["content"]) == 3
        assert observed[1]["messages"][0]["content"] == root_text
        events = [json.loads(line) for line in (tmp_path / "relay.jsonl").read_text().splitlines()]
        assert events[0]["root_images_attached"] == 3
        assert "root_images_attached" not in events[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
