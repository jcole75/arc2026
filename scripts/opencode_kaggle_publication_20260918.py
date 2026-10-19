"""Notebook-source replacement: stable, cumulative, hash-bound publication."""

def _mirror_submission(path, challenges):
    def signature(paths):
        try:
            result = []
            for candidate in paths:
                stat = candidate.stat()
                result.append([stat.st_dev, stat.st_ino, stat.st_size,
                               stat.st_mtime_ns, stat.st_ctime_ns])
            return result
        except OSError:
            return None

    inputs = (path, path.with_name("records.json"))
    outputs = (ROOT_SUBMISSION, WORK / "submission.json")
    challenge_shape = [[task_id, len(task.get("test") or [])]
                       for task_id, task in challenges.items()]
    input_signature = signature(inputs)
    cache = STATE.get("unchanged_publication_cache", {})
    if (input_signature is not None and cache.get("path") == str(path)
            and cache.get("challenge_shape") == challenge_shape
            and cache.get("inputs") == input_signature
            and cache.get("outputs") is not None
            and cache.get("outputs") == signature(outputs)):
        return True
    try:
        payload = json.loads(path.read_text())
        if not _valid_submission(payload, challenges):
            raise ValueError("incomplete submission shape or invalid grids")
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        sha = hashlib.sha256(raw).hexdigest()
        bound = _read_bound_records(path, sha)
        if bound is None:
            return False  # Writer is between output and matching records commits.
        sequence = bound["metadata"].get("checkpoint_sequence")
        if type(sequence) is not int or sequence < 1:
            raise ValueError("invalid checkpoint sequence")
        committed = {}
        records = bound["payload"].get("records", [])
        if not isinstance(records, list):
            raise ValueError("checkpoint records must be a list")
        for row in records:
            if not isinstance(row, dict):
                raise ValueError("checkpoint record must be an object")
            task_id, index = row.get("task_id"), row.get("test_index")
            if task_id not in challenges or type(index) is not int:
                raise ValueError("invalid record identity")
            if not 0 <= index < len(challenges[task_id]["test"]):
                raise ValueError("invalid record test index")
            for attempt in ("attempt_1", "attempt_2"):
                grid = row.get(attempt)
                if _valid_grid(grid) and payload[task_id][index][attempt] == grid:
                    key = f"{task_id}/{index}/{attempt}"
                    committed[key] = hashlib.sha256(json.dumps(grid).encode()).hexdigest()
        previous = STATE.get("published_runner_checkpoint", {})
        if previous and previous.get("path") == str(path):
            if sequence < previous["sequence"]:
                raise ValueError("stale checkpoint sequence")
            if sequence == previous["sequence"] and sha != previous["sha256"]:
                raise ValueError("checkpoint identity changed at the same sequence")
            for key, value in previous["committed_attempts"].items():
                if committed.get(key) != value:
                    raise ValueError("completed prediction removed or changed: " + key)
        _atomic_submission(payload, challenges)
        STATE["published_runner_checkpoint"] = {
            "path": str(path), "sequence": sequence, "sha256": sha,
            "committed_attempts": committed,
            "committed_attempt_count": len(committed),
        }
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        errors = STATE.setdefault("checkpoint_rejections", [])
        errors.append({"path": str(path), "error": str(exc)[:300]})
        del errors[:-20]
        return False
    # Scoring is observational and must never undo successful publication.
    try:
        _observe_submission(payload, path)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        STATE["last_observation_error"] = str(exc)[:300]
    else:
        # The runner atomically replaces both files. Cache only a fully checked,
        # observed checkpoint whose inputs remained stable through publication.
        # Changed/deleted destinations force revalidation and republishing.
        if input_signature is not None and input_signature == signature(inputs):
            STATE["unchanged_publication_cache"] = {
                "path": str(path), "challenge_shape": challenge_shape,
                "inputs": input_signature, "outputs": signature(outputs),
            }
    return True
