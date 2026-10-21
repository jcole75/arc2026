#!/usr/bin/env python3
"""A BF16 MTP drafter dir for vLLM from Intel's original drafter tensors (no requantization, byte-level, no torch).

albucino's runtime/mtp-int4-g32 drafter keeps its dense tensors in BF16, but its routed experts are INT4 group-32
derived from RadixArk's NVFP4 (quantized twice). Intel/Qwen3.8-Flash-Next-W4A16-AutoRound's
model_extra_tensors.safetensors carries the same MTP layer entirely in BF16 (29 dense + 1,536 expert tensors,
5.21 GB). This builds a drafter dir vLLM serves with --speculative-config '{"method": "mtp", "model": OUT}':
  config.json                      albucino's drafter config without its quantization_config, so the MoE is
                                   unquantized (under --moe-backend marlin, run with ARC2_FNX_UNQUANT_MOE=triton)
  model_extra_tensors.safetensors  Intel's file (a symlink; a copy where symlinks are refused)
  embed_head.safetensors           the albucino drafter's non-mtp tensors (embedding, lm_head), byte for byte: vLLM
                                   shares the target's for MTP, but its loader wants every parameter in the files
  model.safetensors.index.json, DRAFT_RECEIPT.json, and albucino's other small files (provenance)
Checks: every Intel tensor is mtp.* and BF16 (1,536 routed-expert tensors), and every albucino non-expert tensor
that Intel's file also has matches in shape and dtype (so names match what the working drafter loads); the ones
Intel's file lacks (embedding, lm_head) are carried over.
Usage: make_bf16_drafter.py SRC_DRAFT_DIR INTEL_EXTRA_FILE OUT_DIR [--expect-sha256 HEX]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safetensors_raw as st  # noqa: E402

INTEL_NAME = "model_extra_tensors.safetensors"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(st.CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def drop_quant(cfg: dict) -> list[str]:
    dropped = []
    for where, c in (("", cfg), ("text_config.", cfg.get("text_config") or {})):
        if "quantization_config" in c:
            c.pop("quantization_config")
            dropped.append(where + "quantization_config")
    return dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_draft", type=Path)
    ap.add_argument("intel_file", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--expect-sha256", default=None)
    a = ap.parse_args()

    digest = None
    if a.expect_sha256:
        digest = sha256(a.intel_file)
        if digest != a.expect_sha256.lower():
            sys.exit(f"sha256 mismatch for {a.intel_file}: {digest}")
    intel, _ = st.read_header(a.intel_file)
    inames = st.tensor_names(intel)
    bad = [n for n in inames if not n.startswith("mtp.") or intel[n]["dtype"] != "BF16"]
    if bad:
        sys.exit(f"{len(bad)} Intel tensors are not BF16 mtp.*: {bad[:5]}")

    src_files = sorted(a.src_draft.glob("*.safetensors"))
    if not src_files:
        sys.exit(f"no safetensors in {a.src_draft}")
    experts = sum(1 for n in inames if ".experts." in n)
    if experts != 512 * 3:
        sys.exit(f"Intel's file has {experts} routed-expert tensors, expected 1536")
    writer, carried, dense_checked, mismatch = st.Writer(), [], 0, []
    for f in src_files:
        header, start = st.read_header(f)
        for n in st.tensor_names(header):
            if ".experts." in n:  # albucino's INT4 routed experts: replaced by Intel's BF16 ones
                continue
            e, i = header[n], intel.get(n)
            if i is None:  # embedding / lm_head (or any tensor Intel's file lacks): carried byte for byte
                writer.add_copy(n, f, header, start)
                carried.append(n)
            elif i["shape"] != e["shape"] or i["dtype"] != e["dtype"]:
                mismatch.append((n, e["dtype"], e["shape"], i["dtype"], i["shape"]))
            else:
                dense_checked += 1
    if mismatch:
        sys.exit(f"{len(mismatch)} albucino dense tensors differ from Intel's: {mismatch[:3]}")
    if not dense_checked:
        sys.exit("no albucino dense tensor name matches Intel's file: naming differs")

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((a.src_draft / "config.json").read_text())
    dropped = drop_quant(cfg)
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for f in a.src_draft.iterdir():  # small provenance / generation files; no weights, index or quant configs
        if (f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json")
                and "quant" not in f.name and f.stat().st_size < 50 << 20):
            shutil.copy2(f, a.out / f.name)
    link = a.out / INTEL_NAME
    if link.exists() or link.is_symlink():
        link.unlink()
    try:
        link.symlink_to(a.intel_file.resolve())
    except OSError:  # no symlink privilege (Windows tests)
        shutil.copy2(a.intel_file, link)
    nbytes = writer.write(a.out / "embed_head.safetensors", metadata={"format": "pt"})
    wmap = {n: INTEL_NAME for n in inames}
    wmap.update({n: "embed_head.safetensors" for n in carried})
    (a.out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": a.intel_file.stat().st_size + nbytes}, "weight_map": wmap}, indent=1) + "\n")
    receipt = {"intel_file": str(a.intel_file), "intel_sha256": digest, "intel_tensors": len(inames),
               "intel_expert_tensors": experts, "intel_dense_tensors": len(inames) - experts,
               "albucino_dense_checked": dense_checked, "carried": carried, "embed_head_bytes": nbytes,
               "config_dropped": dropped, "src_draft": str(a.src_draft)}
    (a.out / "DRAFT_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print("DRAFT_OK", json.dumps({k: v for k, v in receipt.items() if k != "carried"}))


if __name__ == "__main__":
    main()
