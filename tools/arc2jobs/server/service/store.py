"""Object storage for arc2-jobs: one GCS bucket holds config, uploads, jobs, the queue and the spend ledger.

Every caller goes through this small interface so tests can swap in MemStore.
"""
from __future__ import annotations

import json


class Store:
    def read_bytes(self, name: str) -> bytes | None: ...
    def write_bytes(self, name: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def size(self, name: str) -> int | None: ...
    def list_meta(self, prefix: str) -> list[tuple[str, int]]: ...
    def read_range(self, name: str, start: int, end: int) -> bytes: ...   # end inclusive
    def delete(self, name: str) -> None: ...

    def read_json(self, name: str):
        raw = self.read_bytes(name)
        return None if raw is None else json.loads(raw)

    def write_json(self, name: str, obj) -> None:
        self.write_bytes(name, json.dumps(obj, indent=1, sort_keys=True).encode(), "application/json")

    def list(self, prefix: str) -> list[str]:
        return [n for n, _ in self.list_meta(prefix)]


class GcsStore(Store):
    def __init__(self, bucket: str):
        from google.cloud import storage
        self.bucket_name = bucket
        self.b = storage.Client().bucket(bucket)

    def read_bytes(self, name):
        from google.api_core.exceptions import NotFound
        try:
            return self.b.blob(name).download_as_bytes()
        except NotFound:
            return None

    def write_bytes(self, name, data, content_type="application/octet-stream"):
        self.b.blob(name).upload_from_string(data, content_type=content_type)

    def size(self, name):
        blob = self.b.get_blob(name)
        return None if blob is None else blob.size

    def list_meta(self, prefix):
        return sorted((bl.name, bl.size) for bl in self.b.client.list_blobs(self.b, prefix=prefix))

    def read_range(self, name, start, end):
        return self.b.blob(name).download_as_bytes(start=start, end=end)

    def delete(self, name):
        from google.api_core.exceptions import NotFound
        try:
            self.b.blob(name).delete()
        except NotFound:
            pass


class MemStore(Store):
    """In-memory store for tests."""

    def __init__(self):
        self.objs: dict[str, bytes] = {}
        self.bucket_name = "test-bucket"

    def read_bytes(self, name):
        return self.objs.get(name)

    def write_bytes(self, name, data, content_type="application/octet-stream"):
        self.objs[name] = bytes(data)

    def size(self, name):
        return len(self.objs[name]) if name in self.objs else None

    def list_meta(self, prefix):
        return sorted((n, len(v)) for n, v in self.objs.items() if n.startswith(prefix))

    def read_range(self, name, start, end):
        return self.objs[name][start:end + 1]

    def delete(self, name):
        self.objs.pop(name, None)
