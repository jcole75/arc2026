# Nonthinking rescue: seed-10 matched result

The corrected run `opencode_rlm27_nowrite6_nonthinking_resume_halfbudget_random15_20260910_validationfix2` reached **2/15 official top-1 and top-2 points (13.33%) in 994.21 seconds**, including model startup and cleanup. Thirteen tasks remained unfinished under the global 990-second cutoff. The submitted grids are byte-identical to the thinking-rescue seed-10 control (SHA256 `7d215c547af050df4129b33e7f5eec489eff1d8d4921b43c0a59a4c0e643f955`). No query answers entered generation or selection.

| Matched seed-10 run | Official top-2 | Total seconds | Points/hour | Recorded tokens, lower bound |
|---|---:|---:|---:|---:|
| Thinking rescue after six unchanged steps | 2/15 | 993.58 | 7.25 | 2,176,749 |
| Nonthinking rescue after six unchanged steps | 2/15 | 994.21 | 7.24 | 15,258,848 |

The new capture has 459 requests, 441 with final usage and 18 incomplete. Recorded prompt usage is 14,927,444 tokens and completion usage 331,404. About seven times as much recorded traffic does not mean seven times compute: prefix-cache use has not been aggregated. Nevertheless, this is no evidence of a score/hour improvement. The first host-observed point arrived at 632.96 seconds versus 698.05 for control; the second at 776.93 versus 761.15. There is no consistent earlier-delivery gain.

Native wire observations confirmed 53 rescue requests explicitly disabled thinking and retained the 32,000-token request allowance. Initial reasoning and helpers were unchanged. The same-session override lasted throughout rescue, including repeated repairs. This motivates a narrower next test: nonthinking candidate delivery followed by ordinary reasoning for repairs based on training examples only. A precommitted seed-09 repeat is already running; it is a repeated measurement on the same exposed panel, not an independent confirmation set.

The bare first launch failed due to a missing outer CLI flag, taking 294.92 seconds with no ARC inference. A subsequent packaging attempt was rejected before model startup because reformatting changed the frozen input hash. Both remain recorded as infrastructure failures; neither is zero-scored as model evidence. The measured corrected run passed actual input validation, outer parser and bounded-worker checks.

The goal remains unmet: score is below 40%; there is no held-out confirmation or new four-L4 throughput evidence. Email report with score-time chart sent as Gmail message `1a089ca24e87f1d5`.

A follow-up cache audit found that none of the 441 final usage objects exposes cached-token details. Cache savings therefore remain unknown, not zero (`CACHE_USAGE_AUDIT.json`).
