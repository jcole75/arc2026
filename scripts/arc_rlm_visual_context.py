"""Host-owned board images for the RLM root; query pixels never enter its filesystem."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from render_arc_visual_task import PALETTE, render_task


IMAGE_MARKER = "[ARC supplied board images]"
IMAGE_PROMPT = (
    IMAGE_MARKER + "\nThe attached images show the supplied training pairs and query inputs. "
    "Their labels identify the split, example number, and input/output role. "
    "Exact training grids remain available in the REPL; exact query grids are in this prompt."
)


def prepare_visual_context(task: dict, fixture_dir: Path, *, cell_size: int = 32) -> dict:
    # render_task rejects query outputs and validates every grid before any files are written.
    panels = render_task(task, cell_size=cell_size, separate_boards=True)
    directory = fixture_dir / "root-board-images"
    directory.mkdir(exist_ok=False)
    manifest = {
        "schema": "arc-rlm-root-images-v1", "marker": IMAGE_MARKER,
        "cell_size": cell_size, "palette": PALETTE, "query_outputs_present": False,
        "delivery": "host relay only; no image files mounted into agent workspace",
        "panels": [],
    }
    for panel in panels:
        (directory / panel["name"]).write_bytes(panel["png"])
        manifest["panels"].append({k: v for k, v in panel.items() if k != "png"})
    path = directory / "manifest.json"
    serialized = (json.dumps(manifest, indent=2) + "\n").encode()
    path.write_bytes(serialized)
    return {"manifest_path": str(path), "manifest_sha256": hashlib.sha256(serialized).hexdigest(),
            "image_count": len(panels), "cell_size": cell_size, "query_outputs_present": False}


def load_visual_context(receipt: dict) -> dict:
    path = Path(receipt["manifest_path"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["manifest_sha256"]:
        raise ValueError("Root image manifest changed")
    manifest = json.loads(raw)
    parts, hashes = [], []
    for panel in manifest["panels"]:
        name = panel["name"]
        if Path(name).name != name:
            raise ValueError("Invalid root image filename")
        image_path = path.parent / name
        if image_path.is_symlink():
            raise ValueError("Root image must not be a symlink")
        png = image_path.read_bytes()
        digest = hashlib.sha256(png).hexdigest()
        if digest != panel["sha256"] or not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Root image changed or is not PNG")
        parts.extend([
            {"type": "text", "text": name},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
        ])
        hashes.append(digest)
    return {"marker": manifest["marker"], "parts": parts, "sha256": hashes}
