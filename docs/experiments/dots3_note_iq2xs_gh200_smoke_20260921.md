# dots3-note IQ2_XS GH200 smoke

Status: **downloaded, verified, and queued behind the currently running RLVR arm** on 2026-09-21. No dots3 inference result exists yet.

The experiment tests the pinned `bartowski/dots-studio_dots3-note-prev-GGUF` revision `b5e996be8568b43a95c1b2ab9ae1ec0eab6cf6a0`. Its three IQ2_XS shards total 84,256,657,856 bytes and live on the GH200 local root volume rather than NFS. The fetch receipt and SHA-256 manifest are under `/home/ubuntu/arc2026-staged/dots3-note-iq2xs-fetch-20260921`.

The guarded runner uses llama.cpp commit `58367713a6935c0810103378144008df32e3d5db`, CUDA SM90, full GPU offload, Q8 KV, flash attention, MTP, two slots, and 32,768 total context tokens. It first records model admission, ready-state GPU memory, and a short chat throughput probe. If those pass, it runs two tasks from the same four-task/eight-query panel used by the prior Swift GH200 pilot through the current OpenCode ARC harness. The two tasks run concurrently with 16,384 configured context tokens and an 8,192-token output ceiling. Test labels are absent from the deployed challenge and scoring occurs only after generation.

The 7,200-second external ARC cap is a safety bound for this first compatibility test, not a proposed competition policy. Promotion requires usable tool calls/artifacts, nonzero verifier/scoring signal, and measured throughput. A successful fit on GH200 is evidence that a 96 GB RTX PRO 6000 Blackwell may fit the same **text-only** quant; it is not proof until the peak-memory result is compared with the target card's reported VRAM. A 48 GB RTX 6000 Ada would not fit this full-GPU configuration. The optional BF16/F16 multimodal projector is another 15.55 GB, so IQ2_XS plus a fully GPU-resident vision encoder is too tight for 96 GB. ARC-3 vision would need CPU projector offload, a smaller language quant such as IQ2_XXS, or a text/state interface.

Local launch sources:

- `scripts/fetch_gh200_dots3_note_iq2xs_20260921.sh`
- `scripts/run_gh200_dots3_note_iq2xs_opencode_smoke_20260921.sh`

Remote systemd units:

- fetch (complete): `arc-dots3-iq2xs-fetch-20260921-v2.service`
- guarded evaluator (queued): `arc-dots3-iq2xs-opencode-smoke-20260921.service`
