#!/usr/bin/env python3
"""Stream one Kaggle dataset file to disk without buffering it in RAM."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--progress-mib", type=int, default=256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".part")
    if args.output.exists() or partial.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        download = ApiDownloadDatasetRequest()
        download.owner_slug = args.owner
        download.dataset_slug = args.dataset
        download.file_name = args.file
        # The generated high-level method eagerly materializes response.content
        # in current Kaggle SDK releases, despite returning a requests object.
        # Prepare the same authenticated request but send it with stream=True
        # so a multi-GB GGUF never accumulates in RAM.
        generated = client.datasets.dataset_api_client._client
        prepared = generated._prepare_request(
            "datasets.DatasetApiService",
            "ApiDownloadDataset",
            download,
        )
        send_settings = generated._session.merge_environment_settings(
            prepared.url,
            {},
            None,
            None,
            None,
        )
        send_settings["stream"] = True
        response = generated._session.send(prepared, **send_settings)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        started = time.monotonic()
        written = 0
        next_progress = args.progress_mib * 1024 * 1024
        with partial.open("xb") as handle:
            for chunk in response.iter_content(args.chunk_mib * 1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if written >= next_progress:
                    elapsed = max(time.monotonic() - started, 1e-9)
                    print(
                        f"{written}/{total} {written / elapsed / 1048576:.1f} MiB/s",
                        flush=True,
                    )
                    next_progress += args.progress_mib * 1024 * 1024
            handle.flush()
            os.fsync(handle.fileno())
        response.close()
    os.replace(partial, args.output)
    print(f"DONE {written}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
