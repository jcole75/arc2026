# Vast multi-GPU follow-up options

Read-only Vast API search at `2026-09-08T04:34:59Z` found no rentable
four-L4 offer. The query requested `gpu_name=L4`, `num_gpus=4`,
`rentable=true`, with no price or reliability restriction. The API returned
zero offers. Two four-L4 listings were visible but unavailable: one was
already rented and the other was marked non-rentable. The old four-L4
instance `50192591` is still reported active by the API and remains preserved;
it is not a replacement target.

The only currently rentable four-GPU alternative returned by a broader GPU
check is one four-A10 offer (offer `44544436`, Netherlands): 4 x 23,028 MiB,
reliability `0.9995977`, approximately 915 Mbps, and `$0.9627/hour`. It is a
different GPU and therefore is not a valid L4 speed comparison. It was not
rented.

The validated two-L4 instance `50208893` remains the active comparison host.
Its Qwen3.8-27B NVFP4 TP2 server is healthy on loopback port 8040 with
65,536-token context, 8 GiB KV allocation per GPU, and the vLLM Qwen3 tool
parser. A future four-L4 run can reuse the v5.3.0 PRoot and native OpenCode
bundle already admitted on that host. The deployment choices are:

1. Rent a matching verified four-L4 offer when one appears, then use TP4 for
   the 27B reference or four independent workers for a throughput experiment.
2. Use the current two-L4 host for the matched RLM/native measurements while
   polling for a matching four-L4 offer.
3. Use the four-A10 offer only as a separately labeled hardware experiment if
   a cross-GPU result is useful; it should not replace the L4 comparison.

No lifecycle or rental mutation was performed by this audit.
