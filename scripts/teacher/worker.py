"""Trusted execution harness, bound alone inside the candidate's Bubblewrap sandbox."""
import copy
import contextlib
import io
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
try:
    payload = json.load(sys.stdin)
    namespace = {}
    # Candidate stdout cannot corrupt the harness's JSON result.
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(payload["program"], "<transform>", "exec"), namespace)
        function = namespace["transform"]
        results = []
        for grid in payload["grids"]:
            first, second = copy.deepcopy(grid), copy.deepcopy(grid)
            output = function(first)
            repeat = function(second)
            results.append({"output": output, "immutable": first == grid and second == grid,
                            "deterministic": output == repeat})
    print(json.dumps({"results": results}))
except BaseException as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
