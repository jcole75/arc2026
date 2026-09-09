# SSE capture proxy read-ahead audit

The deployed 9B training bundle and both GH120 bundles all contain the same proxy file hash, `7410514ff59a068ac457978eb5311bba0fcf379235f1bfc78fe76a9cedd7080a`. Each uses `upstream.read(64 * 1024)` at line 175 and has no `read1` path.

That implementation delays incremental SSE. A deterministic local HTTP/1.1 chunked stream sent a small `data: first` event, flushed it, and then waited for an explicit release before sending a second event. The old deployed proxy did not forward the first event before release; it appeared after about 0.2135 seconds in the 0.2 second probe window. The workspace `read1` implementation forwarded it before release in about 0.0001 seconds. An earlier old-proxy run with two 350 ms gaps held the first event for about 0.7016 seconds.

The future-only workspace change uses `HTTPResponse.read1(64 * 1024)` when available and falls back to `read(64 * 1024)` for older response doubles. It preserves HTTP framing and the captured entity bytes. The focused regression passed with `2 passed in 0.61s`.

This establishes a real latency problem for partial SSE/helper delivery. It does not establish that buffering explains all helper failures, and it does not imply a reduction in total generation time when only EOF timing is measured. The frozen 9B and GH120 bundles remain unchanged; a replacement run would need the changed file and an updated manifest.
