# Uno teacher and proposal GPU correctness gate

The local RTX 3090 gate passed on September 9, 2026. The experimental Uno
runtime can apply an always-on teacher adapter together with a draft-only
proposal adapter on a tiny synthetic Qwen3 model. This removes a prerequisite
for testing the real NVARC post-TTT teacher; it does not establish full-model
equivalence, lossless sequence decoding, ARC accuracy or a speedup.

## Verified scope

The model has two layers, a 16-token vocabulary and random fixed weights.
Both adapters affect Q projections only. Three fixed prompts compare BF16 HF
base and additive-teacher references against the corresponding Uno paths.
The HF reference applies the two low-rank projections during forward, without
merging their product into rounded BF16 base weights.

| Check | Result |
| --- | --- |
| Base reference maximum logit error | 0.001953125 on all three prompts |
| Teacher reference maximum logit errors | 0.001953125, 0.001953125, 0.005859375 |
| Teacher greedy tokens | 3/3 match the HF reference |
| Omitted-teacher negative control | Rejected on all three prompts |
| Proposal effect on seed position | Exactly zero measured logit difference |
| Proposal effect on draft position | 0.034912109375 maximum logit difference |
| CUDA graph replay | Both zero-mask and mixed-mask calls hit captured graphs |

Numerical acceptance remains maximum logit error at most 0.05 **and** matching
greedy token. This tolerance is specific to this synthetic gate and must not
be interpreted as a general lossless-decoding guarantee. Four KV blocks bound
the test's cache allocation. No ARC inputs or labels are loaded.

## Failed r2 and corrected r3

The first GPU run, r2, is preserved as failed. Its negative-control assertion
required every omitted-teacher logit error to exceed 0.05, overlooking the
other acceptance condition. On the second prompt, omission changes the greedy
token from 4 to 1 while the maximum logit error is 0.03851318359375. The actual
teacher acceptance rule therefore rejects omission despite that error being
inside the numerical tolerance.

Revision r3 makes negative-control rejection the logical complement of the
positive reference criterion and retains the measured-effect safeguard.
It changes no prompts, tolerance, source fork, model weights or adapters.
Root verified identical hashes for all seven model/adapter files and identical
measured prompt, masking and graph results between r2 and r3. The result is
not a reclassification of the archived failed run: r3 executed independently
and exited zero. CPU tests cover the predicate and additive reference.

## Artifacts and next gate

- Source manifest: `/media/jcole75/8T/arc2026-runs/uno_ttt_tiny_gpu_gate_20260909_r2/SOURCE_MANIFEST.json`, SHA256 `627c54645bf11d4fffc107bcf1e0938f11ca2158bd425c59e2cfec8adc5ad6c0`.
- Failed r2 result: `/media/jcole75/8T/arc2026-runs/nvarc_uno_tiny_gpu_gate_20260909_r2/RESULT.json`, SHA256 `94944c002f3a0b7f4a304262375c8f14b160dce608f331664161178fcf740596`.
- Successful r3 result: `/media/jcole75/8T/arc2026-runs/nvarc_uno_tiny_gpu_gate_20260909_r3/RESULT.json`, SHA256 `61c02cf01b13de35b128320bf609587ae914bd69f5832c5e95b8c66829515223`.
- Root comparison receipt: `/media/jcole75/8T/arc2026-runs/nvarc_uno_tiny_gpu_gate_20260909_r3/ROOT_REVIEW.json`.
- Root launch receipts are sibling `*_ROOT_LAUNCH.json` files containing exact commands and runner hashes. Both attempts appear in the local dashboard history.

The next required test uses a real post-TTT NVARC 4B teacher, including all
seven projection types and RS-LoRA scaling, then compares complete AR and Uno
sequences from that same teacher. A BF16 test must remain separate from the
deployed 4-bit NVARC configuration. Only after correctness should startup,
TTT, decoding, and total runtime be compared at useful concurrency.
