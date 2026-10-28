"""Zero-copy safetensors access for the router-KD loader (research/router_kd_feasibility_20261022.md section 4).

* :func:`mmap_tensor` / :class:`SafetensorsFile`: tensors as ``torch.from_numpy(np.memmap(...))`` views (BF16 via an int16 view), so the
  102 GB n-gram table and the 59 GB expert cache are paged in on demand, never copied as a whole.
* :class:`DenseSource`: a checkpoint directory with ``model.safetensors.index.json`` (the GH200 NVFP4 checkpoint's BF16 dense tensors, or
  Intel's own shards); names are the HF ``Qwen4ExpForConditionalGeneration`` names (``model.language_model.*``, ``model.visual.*``, ``lm_head``).
* :class:`ExpertCache`: ``scripts/router_recovery.py`` ``arc3-intel-expert-cache-v1`` (``L{NN}.safetensors`` + ``L{NN}.json``: the router and every
  routed expert's ``qweight/qzeros/scales`` of one layer, original names), or any :class:`DenseSource` that also holds the expert tensors.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any, Iterable

import numpy as np

_NP = {"BF16": np.int16, "F16": np.float16, "F32": np.float32, "I32": np.int32, "I64": np.int64, "U8": np.uint8, "I8": np.int8,
       "BOOL": np.bool_, "F64": np.float64, "I16": np.int16, "U16": np.uint16, "F8_E4M3": np.uint8}


def _raise_nofile() -> None:
    """np.memmap keeps one file descriptor per mapped tensor; a full Albucino load maps ~222k tensors (ARC-2, 10-22)."""
    try:
        import resource  # noqa: PLC0415

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < hard:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ImportError, ValueError, OSError):
        pass


_raise_nofile()


class CheckpointError(ValueError):
    pass


def read_header(path: Path | str) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return n, json.loads(fh.read(n))


class SafetensorsFile:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.n_header, self.header = read_header(self.path)
        self.base = 8 + self.n_header
        self.header.pop("__metadata__", None)

    def names(self) -> list[str]:
        return list(self.header)

    def meta(self, name: str) -> dict[str, Any]:
        return self.header[name]

    def get(self, name: str):
        """A torch tensor viewing the file (read-only memmap; BF16 is reinterpreted, not converted)."""
        import torch  # noqa: PLC0415

        meta = self.header[name]
        dtype = meta["dtype"]
        if dtype not in _NP:
            raise CheckpointError(f"{self.path}:{name}: dtype {dtype} unsupported")
        start, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        count = int(np.prod(shape)) if shape else 1
        if end - start != count * np.dtype(_NP[dtype]).itemsize:
            raise CheckpointError(f"{self.path}:{name}: byte size does not match shape {shape} {dtype}")
        itemsize = np.dtype(_NP[dtype]).itemsize
        if count == 0:
            arr = np.zeros(shape, _NP[dtype])
        elif (self.base + start) % itemsize == 0:  # one shared mapping per file: no file descriptor per tensor
            if getattr(self, "_mm", None) is None:
                self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
            arr = self._mm[self.base + start:self.base + end].view(_NP[dtype]).reshape(shape)
        else:
            arr = np.memmap(self.path, dtype=_NP[dtype], mode="r", offset=self.base + start, shape=shape)
        import warnings  # noqa: PLC0415

        with warnings.catch_warnings():  # read-only memmap -> torch warns about non-writable arrays; we never write to these
            warnings.simplefilter("ignore", UserWarning)
            t = torch.from_numpy(arr)
        if dtype == "F8_E4M3":  # Albucino FP8 PLE n-gram shards
            return t.view(torch.float8_e4m3fn)
        return t.view(torch.bfloat16) if dtype == "BF16" else t


def mmap_tensor(path: Path | str, name: str):
    return SafetensorsFile(path).get(name)


class DenseSource:
    """Tensors by name across the shards of a checkpoint directory (``model.safetensors.index.json``), or explicit files."""

    def __init__(self, directory: Path | str | None = None, files: Iterable[Path | str] = ()):
        self.files: dict[str, SafetensorsFile] = {}
        self.where: dict[str, str] = {}
        if directory is not None:
            directory = Path(directory)
            index = directory / "model.safetensors.index.json"
            if index.exists():
                wm = json.loads(index.read_text())["weight_map"]
                for name, fname in wm.items():
                    self.where[name] = str(directory / fname)
            else:
                files = list(files) + sorted(directory.glob("*.safetensors"))
        for f in files:
            sf = self._file(f)
            for name in sf.names():
                self.where.setdefault(name, str(sf.path))

    def _file(self, path: Path | str) -> SafetensorsFile:
        key = str(path)
        if key not in self.files:
            self.files[key] = SafetensorsFile(path)
        return self.files[key]

    def __contains__(self, name: str) -> bool:
        return name in self.where

    def names(self) -> list[str]:
        return list(self.where)

    def get(self, name: str):
        if name not in self.where:
            raise CheckpointError(f"{name} not in the checkpoint")
        return self._file(self.where[name]).get(name)

    def meta(self, name: str) -> dict[str, Any]:
        return self._file(self.where[name]).meta(name)


class ExpertCache:
    """Per-layer expert tensors: the ``arc3-intel-expert-cache-v1`` directory (``verify`` checks each layer file's size and, optionally,
    SHA-256 against ``L{NN}.json`` when the layer is first opened), or a :class:`DenseSource` holding the expert tensors."""

    def __init__(self, directory: Path | str | None = None, *, source: DenseSource | None = None, verify_sha: bool = False):
        self.dir = Path(directory) if directory is not None else None
        self.source = source
        self.verify_sha = verify_sha
        self._layers: dict[int, SafetensorsFile] = {}
        if self.dir is None and source is None:
            raise CheckpointError("need an expert cache directory or a dense source with the expert tensors")

    def _layer(self, layer: int) -> SafetensorsFile:
        if layer not in self._layers:
            path = self.dir / f"L{layer:02d}.safetensors"
            meta = json.loads((self.dir / f"L{layer:02d}.json").read_text())
            if path.stat().st_size != int(meta["bytes"]):
                raise CheckpointError(f"{path}: size differs from L{layer:02d}.json")
            if self.verify_sha:
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for blob in iter(lambda: fh.read(1 << 24), b""):
                        h.update(blob)
                if h.hexdigest() != meta["file_sha256"]:
                    raise CheckpointError(f"{path}: SHA-256 differs from L{layer:02d}.json")
            self._layers[layer] = SafetensorsFile(path)
        return self._layers[layer]

    def getter(self, layer: int):
        if self.dir is not None:
            f = self._layer(layer)
            return f.get
        return self.source.get


def write_safetensors(path: Path | str, tensors: dict[str, Any], metadata: dict[str, str] | None = None) -> None:
    """Minimal writer for torch tensors: BF16 written bit for bit.  A value may also be a lazy ``(shape, dtype, fn)`` triple
    (``fn()`` returns the tensor): the header is built from shapes alone and tensors are produced and written one at a time, so
    a merged dense (5 GB, fn_rl) never sits in host RAM twice (fnxrl192-002 on the 176 GB RTX box, 10-27)."""
    import torch  # noqa: PLC0415

    tags = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.int32: "I32", torch.int64: "I64",
            torch.uint8: "U8", torch.int8: "I8", torch.bool: "BOOL", torch.float64: "F64", torch.int16: "I16", torch.float8_e4m3fn: "F8_E4M3"}
    specs = {name: v if isinstance(v, tuple) else (tuple(v.shape), v.dtype, lambda v=v: v) for name, v in tensors.items()}
    header: dict[str, Any] = {"__metadata__": dict(metadata or {})}
    offset = 0
    for name, (shape, dtype, _) in specs.items():
        n = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        header[name] = {"dtype": tags[dtype], "shape": list(shape), "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for name, (shape, dtype, fn) in specs.items():
            t = fn().detach().contiguous().cpu()
            if tuple(t.shape) != tuple(shape) or t.dtype != dtype:
                raise ValueError(f"{name}: produced {tuple(t.shape)} {t.dtype}, header says {tuple(shape)} {dtype}")
            fh.write((t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t).numpy().tobytes())
            del t
    tmp.replace(path)
