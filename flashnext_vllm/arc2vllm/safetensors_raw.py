"""Byte-level safetensors reading and writing, without torch.

A safetensors file is an 8-byte little-endian header length, a JSON header, then raw tensor bytes. Copying
byte ranges keeps every dtype exact (NVFP4 uint8, FP8 scales, BF16) with no conversion.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
               "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
CHUNK = 64 << 20


def read_header(path: Path) -> tuple[dict, int]:
    """Return ({name: {dtype, shape, data_offsets}}, absolute offset of the data section)."""
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
    return header, 8 + n


def tensor_names(header: dict) -> list[str]:
    return [k for k in header if k != "__metadata__"]


def row_bytes(entry: dict) -> int:
    """Bytes in one leading-dimension row of a tensor."""
    per = DTYPE_BYTES[entry["dtype"]]
    for dim in entry["shape"][1:]:
        per *= dim
    return per


class Writer:
    """Build one safetensors file from byte ranges of other files, streamed in chunks."""

    def __init__(self):
        self.items = []  # (name, dtype, shape, [(src_path, abs_start, length), ...])

    def add_copy(self, name: str, src: Path, header: dict, data_start: int, rename: str | None = None):
        e = header[name]
        a, b = e["data_offsets"]
        self.items.append((rename or name, e["dtype"], list(e["shape"]), [(src, data_start + a, b - a)]))

    def add_rows(self, name: str, src: Path, header: dict, data_start: int, rows: list[int], rename: str | None = None):
        """Copy selected leading-dimension rows (in the given order)."""
        e = header[name]
        a, _ = e["data_offsets"]
        rb = row_bytes(e)
        if any(not 0 <= r < e["shape"][0] for r in rows):
            raise ValueError(f"row index out of range for {name}")
        pieces, run = [], None
        for r in rows:  # merge consecutive rows into one range
            start = data_start + a + r * rb
            if run and run[0] + run[1] == start:
                run[1] += rb
            else:
                if run:
                    pieces.append((src, run[0], run[1]))
                run = [start, rb]
        if run:
            pieces.append((src, run[0], run[1]))
        self.items.append((rename or name, e["dtype"], [len(rows)] + list(e["shape"][1:]), pieces))

    def write(self, out: Path, metadata: dict | None = None) -> int:
        header, offset = {}, 0
        for name, dtype, shape, pieces in self.items:
            size = sum(p[2] for p in pieces)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        if metadata:
            header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)  # keep the data section 8-byte aligned
        tmp = out.with_suffix(out.suffix + ".part")
        handles = {}
        try:
            with open(tmp, "wb") as fo:
                fo.write(struct.pack("<Q", len(blob)))
                fo.write(blob)
                for _, _, _, pieces in self.items:
                    for src, start, length in pieces:
                        fh = handles.get(src) or handles.setdefault(src, open(src, "rb"))
                        fh.seek(start)
                        left = length
                        while left:
                            chunk = fh.read(min(CHUNK, left))
                            if not chunk:
                                raise IOError(f"short read in {src}")
                            fo.write(chunk)
                            left -= len(chunk)
        finally:
            for fh in handles.values():
                fh.close()
        tmp.replace(out)
        return offset
