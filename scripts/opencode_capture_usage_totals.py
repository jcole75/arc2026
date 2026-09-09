"""Sum per-request provider usage once; never mix it with solver token totals."""

import json
from pathlib import Path


def _read(path):
    try:
        if path.is_symlink() or not path.is_file():
            return None
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def capture_usage_totals(capture_root: Path) -> dict:
    """Read only immediate capture sidecars, including incomplete request counts.

The final result embeds the last cumulative usage event. Summing individual
stream events would overcount. Cached/reasoning details are already subsets
of prompt/completion counts and are not added again. This is provider-reported
traffic, not independently measured GPU work or billed tokens.
"""
    root = Path(capture_root)
    result = dict(available=False, exact=False, incomplete=True, prompt=0, completion=0,
                  total=0, generation_requests=0, requests_with_usage=0,
                  requests_missing_usage=0, unfinished_or_failed_requests=0,
                  unreadable_request_directories=0,
                  basis="Last provider usage per captured generation request; no solver totals added.")
    if root.is_symlink() or not root.is_dir():
        return result
    for directory in sorted(root.iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            continue
        request = _read(directory / "request.json")
        terminal = _read(directory / "result.json")
        identity = terminal or request
        if identity is None:
            result["unreadable_request_directories"] += 1
            continue
        path = str(identity.get("path", "")).split("?", 1)[0].rstrip("/")
        if identity.get("method") != "POST" or not path.endswith(("/chat/completions", "/responses")):
            continue
        result["generation_requests"] += 1
        if not terminal or not terminal.get("complete") or terminal.get("error"):
            result["unfinished_or_failed_requests"] += 1
        usage = (terminal or {}).get("usage")
        usage = usage if isinstance(usage, dict) else {}
        prompt = _count(usage.get("prompt_tokens", usage.get("input_tokens")))
        completion = _count(usage.get("completion_tokens", usage.get("output_tokens")))
        if prompt is None or completion is None:
            result["requests_missing_usage"] += 1
            continue
        result["requests_with_usage"] += 1
        result["prompt"] += prompt
        result["completion"] += completion
    result["available"] = result["requests_with_usage"] > 0
    result["total"] = result["prompt"] + result["completion"]
    result["incomplete"] = bool(not result["available"] or result["requests_missing_usage"]
                                or result["unfinished_or_failed_requests"]
                                or result["unreadable_request_directories"])
    return result


def combine_usage(rows: list[dict]) -> dict:
    """Combine disjoint task captures; missing/in-flight tasks stay explicit."""
    keys = ("prompt", "completion", "total", "generation_requests", "requests_with_usage",
            "requests_missing_usage", "unfinished_or_failed_requests", "unreadable_request_directories")
    result = {key: sum(row.get(key, 0) for row in rows) for key in keys}
    observed = sum(bool(row.get("available")) for row in rows)
    result.update(available=observed > 0, exact=False,
                  incomplete=not rows or any(row.get("incomplete", True) for row in rows),
                  items_with_usage=observed, items_total=len(rows),
                  tokens_per_item_with_usage=result["total"] / observed if observed else None,
                  basis="Provider-reported captured requests, summed once across disjoint task jobs.")
    return result
