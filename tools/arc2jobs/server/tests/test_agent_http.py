"""box_agent.Gcs against a local stand-in for the GCS JSON API and the metadata server: downloads, simple uploads,
and resumable uploads that the server takes in pieces (308 + Range)."""
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import box_agent


class FakeGcsServer(BaseHTTPRequestHandler):
    objs: dict = {}
    sessions: dict = {}
    accept_at_most = 5 * 2**20   # take at most this much of each resumable PUT, like a server that stops early

    def log_message(self, *a):
        pass

    def reply(self, code, body=b"", headers=None):
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path.endswith("/token"):
            assert self.headers["Metadata-Flavor"] == "Google"
            return self.reply(200, json.dumps({"access_token": "tok", "expires_in": 3600}).encode())
        assert self.headers["Authorization"] == "Bearer tok"
        name = urllib.parse.unquote(u.path.split("/o/", 1)[1])
        if name not in self.objs:
            return self.reply(404)
        self.reply(200, self.objs[name])

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        data = self.body()
        if q["uploadType"] == ["media"]:
            self.objs[q["name"][0]] = data
            return self.reply(200, b"{}")
        sid = str(len(self.sessions))
        self.sessions[sid] = {"name": q["name"][0], "data": b"", "size": int(self.headers["X-Upload-Content-Length"])}
        host = self.headers["Host"]
        self.reply(200, b"", {"Location": f"http://{host}/session/{sid}"})

    def do_PUT(self):
        sid = self.path.rsplit("/", 1)[1]
        s = self.sessions[sid]
        data = self.body()
        rng = self.headers["Content-Range"]               # bytes a-b/total
        start = int(rng.split(" ")[1].split("-")[0])
        assert start == len(s["data"]), (start, len(s["data"]))
        s["data"] += data[:self.accept_at_most]
        if len(s["data"]) == s["size"]:
            self.objs[s["name"]] = s["data"]
            return self.reply(200, b"{}")
        self.reply(308, b"", {"Range": f"bytes=0-{len(s['data']) - 1}"})


@pytest.fixture()
def server(monkeypatch):
    FakeGcsServer.objs, FakeGcsServer.sessions = {}, {}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeGcsServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    monkeypatch.setattr(box_agent, "GCS", base)
    monkeypatch.setattr(box_agent, "MD", base + "/computeMetadata/v1/instance/service-accounts/default/token")
    monkeypatch.setattr(box_agent, "CHUNK", 8 * 2**20)
    yield FakeGcsServer
    srv.shutdown()


def test_download_simple_and_resumable_upload(server, tmp_path):
    g = box_agent.Gcs("b")
    g.put_bytes("jobs/jack/x/a1/DONE.json", b'{"ok": true}')
    assert server.objs["jobs/jack/x/a1/DONE.json"] == b'{"ok": true}'
    big = tmp_path / "big.bin"
    big.write_bytes(bytes(range(256)) * (30 * 2**20 // 256 + 7))          # > SIMPLE_MAX: resumable
    g.upload(big, "jobs/jack/x/a1/working/big bin+1.bin")
    assert server.objs["jobs/jack/x/a1/working/big bin+1.bin"] == big.read_bytes()
    dest = tmp_path / "back.bin"
    g.download("jobs/jack/x/a1/working/big bin+1.bin", dest)
    assert dest.read_bytes() == big.read_bytes()
    with pytest.raises(Exception):
        g.download("jobs/jack/x/a1/missing", tmp_path / "m")
