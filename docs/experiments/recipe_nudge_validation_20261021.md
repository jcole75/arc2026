# Validating the 60s-band recipe: 65k cap + soft commit nudge at ~49k, one pass, no follow-up (2026-10-21)

**Question (user-approved 10-21):** the 60–66 LB band (NguyenThanhNhan, mikelou1) reports one xhigh pass of the 27B at a
65k cap with the model forced to commit a grid after ~49k tokens. Our 10-05 test used vLLM's hard `</think>` cut at
49,152 and lost (24 → 10/50 on holdout30). This test uses the **soft** form: `thinking_token_budget` 61,440 with the
65,536 cap, so vLLM's 80% nudge lands at 49,152 and the hard cut only at 61,440. Two models, same panel/client:

## Flash-Next (INT8 dense, bf16 KV, fp32 state, Humming MoE; 1x RTX PRO 6000 TP1, 16 lanes, 30-output panel)
| arm | finished (stop/length) | answered | solved | tokens | tok/s |
|---|---|---|---|---|---|
| fnxacc-015 no nudge | 30 (21/9) | 21 | **17** | 1.37M | 478 |
| fnxacc-019 nudge (budget 61,440) | 30 (24/6) | 22 | **12** | 1.40M | 517 |

Same outputs, same tokens; the nudge removes a third of the cap-outs and **costs five of seventeen solves**: the model
commits wrong grids when nudged. Closed for Flash-Next.

## 27B NVFP4 (GH200, entry serving n16, eval120 smallest-first, 100-min window)
Control = the second-guess arm of the self-check A/B (first answers only; run earlier today, same serving):
104 outputs reached, 69 stop / 35 length, 38 correct (37% of reached), 4.82M tokens (46k per output, 127k per solve).
Recipe arm `recipe_nudge_eval120_gh200_20261021`: mid-window read at 48 min — 55 reached, 50 stop / 5 length, 21
correct (38% of reached), 40k per output; **matched on the same 56 outputs: control 27 correct / 10 length vs recipe
21 correct / 6 length** (109k vs 82k tokens per solve). Final numbers below when the window closes (~19:00 CT).

### Final (window closed 18:49 CT)
| arm | reached in 100 min | finished (stop/length) | parsed answers | correct | tokens | per output | per solve |
|---|---|---|---|---|---|---|---|
| CTRL (no nudge, first answers only) | 104 | 69 / 35 | 68 | **38** (37% of reached; 56% of parsed) | 4.82M | 46k | 127k |
| RECIPE (budget 61,440 → nudge at 49k) | 122 | 93 / 29 | 91 | **45** (37% of reached; 49% of parsed) | 5.86M | 48k | 130k |

**Matched on the 104 outputs both arms reached: CTRL 38 correct / 35 length (4.82M tokens, 127k per solve) vs RECIPE
37 correct / 24 length (4.99M tokens, 135k per solve).**

The recipe arm's higher reach (122 vs 104) is a confound, not a gain: the control window also served the self-check
A/B's follow-up requests (0.55M tokens), so the two arms did not get equal serving throughput; tokens per output were
equal (46k vs 48k). On the same outputs the nudge is accuracy-neutral (−1, inside noise), turns a third of the
cap-outs into answers that are mostly wrong (parsed-answer precision 56% → 49%), and costs ~3% more tokens.

## Reading (final)
The soft nudge behaves like the hard cut did on 10-05, only milder: fewer dead requests, but the answers it forces
are mostly wrong. Flash-Next loses five of seventeen solves; the 27B is robust to it (−1 of 38 on matched outputs)
but gains nothing in accuracy or coverage, at slightly higher tokens per solve. **Closed on both models.** The 60s band's commit
logic is therefore not what carries them either (after precision and serving speed were ruled out on 10-20/21); what
remains is their harness (external verification / voting) and full coverage. Entries keep uncapped thinking at 65k
(27B) and the gated second-guess.

Scoring: `score_recipe.py` on the GH200 (per-arm totals and the matched-output comparison); Flash-Next arms via
`flashnext_vllm/jobs/fnx_acc/` (`FNX_ACC_THINK_BUDGET`).
