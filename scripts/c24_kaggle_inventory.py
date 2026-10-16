#!/usr/bin/env python3
"""READ ONLY Kaggle discovery. No download, upload, push, submit or mutation API.

Credentials are used only by the local installed Kaggle client. Account ARC-3
resources are listed as metadata only, never opened as data or changed.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def plain(obj):
    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        return plain(obj.to_dict())
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


def collect(out):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    out.mkdir(parents=True, exist_ok=True)
    result = dict(time_ct=datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                  scope="read-only model/dataset metadata; no payloads or mutations", models={}, datasets={}, own={}, file_lists={})
    found = api.model_list(search="Qwen3.8-Flash-Next", page_size=200)
    result["public_model_search"] = plain(found)
    for ref in ("keithtyser/qwen3-8-flash-next-nvfp4",
                "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround",
                "woochangsim/qwen38-flash-next-w4a16-autoround-4c67bf6",
                "dfranzen/albucino-qwen3-8-flash-next-drafter"):
        result["models"][ref] = plain(api.model_get(ref))
    for mine, queries, target in [(False, ("Flash-Next", "albucino", "AutoRound"), result["datasets"]),
                                  (True, ("arc3", "flash", "sglang", "fp8ple", "autoround"), result["own"])]:
        for query in queries:
            rows = []
            exhausted = False
            for page in range(1, 21):
                batch = api.dataset_list(search=query, mine=mine, page=page) or []
                rows.extend(plain(batch))
                if len(batch) < 20:
                    exhausted = True
                    break
            target[query] = dict(rows=rows, pages=page, exhausted=exhausted)
    # Names alone and zero-byte search rows are insufficient attachment evidence.
    for ref in ("mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino",
                "mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-mtp-albucino"):
        rows, token = [], None
        for page in range(1, 21):
            listing = api.dataset_list_files(ref, page_size=200, page_token=token)
            rows.extend(plain(listing.files))
            token = getattr(listing, "next_page_token", None)
            if not token:
                break
        result["file_lists"][ref] = dict(rows=rows, pages=page, exhausted=not token)
    path = out / "kaggle-inventory.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(path=str(path), model_results=len(result["public_model_search"]),
         own_queries={k: dict(count=len(v["rows"]), exhausted=v["exhausted"]) for k, v in result["own"].items()},
         file_counts={k: len(v["rows"]) for k, v in result["file_lists"].items()}), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("/media/jcole75/8T/arc2026-runs/c24-20261016"))
    collect(p.parse_args().output_dir)
