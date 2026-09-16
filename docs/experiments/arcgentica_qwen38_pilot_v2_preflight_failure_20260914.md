# Arcgentica/Qwen pilot v2 preflight failure

The v2 watcher was stopped before its predecessor completed and before any Arcgentica inference began. A deterministic local Agentica client/server smoke found that the upstream Agentica-server enables HTTP/2 but its declared install path did not provide the `h2` package. The server therefore failed during provider construction with `ImportError: Using http2=True, but the 'h2' package is not installed`.

The remote v2 bundle is retained at `/tmp/arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v2`. It has no `output` directory and no model run. V3 adds pinned `h2==4.4.1`, asserts both model and Agentica-server readiness, and otherwise preserves the frozen six tasks, model, Arcgentica prompt, concurrency, agent limits, and one-hour startup-through-cleanup budget.
