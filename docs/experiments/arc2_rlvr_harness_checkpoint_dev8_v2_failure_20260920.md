# Checkpoint dev8 v2 setup failure

Version 2 terminated before model inference because each OpenCode client was
configured with its per-arm vLLM model ID. The pinned harness requires the
canonical client identity `qwen38-nvfp4`, so all records failed routing
admission. This run has no score and is not model evidence.

Version 3 keeps the canonical client identity for every arm and performs an
audited, fail-closed request rewrite at each capture proxy: base remains
`qwen38-nvfp4`, while checkpoint arms route to `checkpoint_4`, `checkpoint_8`,
or `checkpoint_12`. At live admission, all eight workers were active, every
arm had real captured requests, and request receipts showed the intended
per-arm routing.
