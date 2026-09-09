"""Package the Giotto storage repair as verified runtime-file overlays."""

from __future__ import annotations

import base64
import gzip
import hashlib
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_PIPELINE_SHA256 = "54447c621a1f11d5ec5a61ed0913d51074423f1f099dca9fcbc55c29b6160278"
PUBLISHED_EXECUTOR_SHA256 = "b0d1cc4f967daebff8af63b07bf0456defb442ae5231fcb660ef71a2b4647d5b"
MARKER = "# Verified ensemble Giotto storage overlay"


def giotto_overlay_source() -> str:
    overlays = []
    for filename, original_hash in (
        ("pipeline_orchestrator.py", PUBLISHED_PIPELINE_SHA256),
        ("distributed_executor.py", PUBLISHED_EXECUTOR_SHA256),
    ):
        source = (ROOT / "src/modules" / filename).read_bytes()
        compile(source.decode(), filename, "exec")
        overlays.append({
            "filename": filename,
            "original_sha256": original_hash,
            "patched_sha256": hashlib.sha256(source).hexdigest(),
            "payload": base64.b64encode(gzip.compress(source, mtime=0)).decode("ascii"),
        })
    return f'''{MARKER}
import base64 as _gs_base64
import gzip as _gs_gzip
import hashlib as _gs_hashlib
import json as _gs_json
from pathlib import Path as _GsPath

_GIOTTO_STORAGE_FILES = {overlays!r}

def install_ensemble_giotto_storage(runtime_root):
    """Validate every copied input before installing; never mutate the dataset."""
    root = _GsPath(runtime_root)
    prepared = []
    records = []
    for item in _GIOTTO_STORAGE_FILES:
        target = root / "src/modules" / item["filename"]
        original_hash = _gs_hashlib.sha256(target.read_bytes()).hexdigest()
        if original_hash not in (item["original_sha256"], item["patched_sha256"]):
            raise RuntimeError("Giotto runtime changed; refusing unverified storage overlay: " + str(target))
        patched = _gs_gzip.decompress(_gs_base64.b64decode(item["payload"]))
        if _gs_hashlib.sha256(patched).hexdigest() != item["patched_sha256"]:
            raise RuntimeError("Giotto storage overlay payload hash mismatch")
        compile(patched.decode("utf-8"), item["filename"], "exec")
        prepared.append((target, patched))
        records.append({{key: item[key] for key in ("filename", "original_sha256", "patched_sha256")}})
    for target, patched in prepared:
        temporary = target.with_suffix(".py.storage-tmp")
        temporary.write_bytes(patched)
        temporary.replace(target)
    receipt = {{
        "format_version": 1,
        "files": records,
        "policy": "cleanup_task_models_after_durable_prediction_snapshot",
        "solver_recipe_changed": False,
    }}
    receipt_path = root / "giotto_storage_overlay.json"
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(_gs_json.dumps(receipt, sort_keys=True) + "\\n", encoding="utf-8")
    temporary.replace(receipt_path)
    print("Ensemble Giotto storage overlay:", _gs_json.dumps(receipt, sort_keys=True), flush=True)
    return receipt

'''


def patch_giotto_setup_cell(source: str) -> str:
    if MARKER in source:
        return source
    matches = list(re.finditer(r"(?m)^([ ]*)SECONDARY_RUNTIME_READY = True$", source))
    if len(matches) != 1:
        raise ValueError("Giotto runtime extraction completion point changed")
    match = matches[0]
    indent = match.group(1)
    source = (
        source[:match.start()]
        + indent + "install_ensemble_giotto_storage(runtime_root)\n"
        + indent + 'os.environ["GIOTTO_CLEANUP_AFTER_PERSIST"] = "true"\n'
        + source[match.start():]
    )
    source = giotto_overlay_source() + source
    compile(source, "giotto-storage-setup", "exec")
    return source


def patch_standalone_giotto_run_cell(source: str) -> str:
    """Install before imports and after the pipeline's second dataset copy."""
    standalone_marker = "# Standalone Giotto storage bootstrap"
    if standalone_marker in source:
        return source
    expected = "# Run main pipeline\nfrom src import main\nmain.main()"
    if source.strip() != expected:
        raise ValueError("Standalone Giotto pipeline launch contract changed")
    source = giotto_overlay_source() + '''# Standalone Giotto storage bootstrap
import os as _gs_os
import sys as _gs_sys

# A previous interactive run may have cached the old implementation. Restart
# that session rather than mixing old Python objects with repaired worker files.
for _gs_name in (
    "src.main", "src.modules.pipeline_orchestrator",
    "src.modules.distributed_executor",
):
    if _gs_name in _gs_sys.modules:
        raise RuntimeError("Restart the Kaggle session before running the storage repair: " + _gs_name)

_gs_runtime_root = _GsPath.cwd()
_gs_os.environ["GIOTTO_CLEANUP_AFTER_PERSIST"] = "true"
install_ensemble_giotto_storage(_gs_runtime_root)

from src.modules import utils as _gs_utils
_gs_original_copy = _gs_utils.copy_code_from_dataset

def _gs_copy_and_restore_storage():
    # initialize_environment performs a second copy. Restore both repaired
    # modules before it returns so spawned workers import the same code.
    copied = _gs_original_copy()
    install_ensemble_giotto_storage(_gs_runtime_root)
    return copied

_gs_utils.copy_code_from_dataset = _gs_copy_and_restore_storage
try:
    from src import main
    main.main()
finally:
    _gs_utils.copy_code_from_dataset = _gs_original_copy
'''
    compile(source, "standalone-giotto-storage-run", "exec")
    return source
