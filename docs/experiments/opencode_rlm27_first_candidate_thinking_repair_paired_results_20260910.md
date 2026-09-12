# First-candidate thinking-repair paired result

| Same exposed random15 panel (23 test outputs) | Seed10 output hits | Seed09 output hits | Combined runtime | Combined output hits |
|---|---:|---:|---:|---:|
| Usual strong original | 7/23 | 1/23 | 4200.19s | 8/46 |
| Matched thinking-rescue control | 2/23 | 2/23 | 1987.22s | 4/46 |
| First candidate then thinking repair | 6/23 | 2/23 | 1987.11s | 8/46 |

These are **Kaggle-equivalent, output-weighted top-1/top-2 hits** (equal here), with startup and cleanup included. The earlier 6/15, 1/15, 5/15 and 2/15 numbers were task-macro points and overstated official rates on this multi-output panel. These are repeated measurements on the same fifteen tasks, not thirty independent tasks. The new arm matches the original paired output total while using about 47.3% of its time. This is promising efficiency evidence, not proof of stable 40% accuracy. The 40% gate is **10/23 outputs** on this panel; the best fast run is 6/23. No independent confirmation or physical four-L4 result exists.

The new seed09 run ended budget-censored at 993.89s with 2 tasks/2 queries returned; thirteen tasks remained unfinished. Recorded usage is a lower bound: 5,307,517 prompt + 373,336 completion = 5,680,853 tokens, from 224 requests (195 final usage, 29 incomplete). It ties its control, so the gain over the matched control remains concentrated in seed10. Exact cutoff prediction hashes were unchanged, and final scoring was host-only.

The output-weighted correction was reconstructed on September 12 from the frozen checkpoint curves and independently checked against the hash-consistent saved submissions for both original runs. The relevant host receipts are `eval_out/opencode_original_current_source_random15_20260909/live_score/OFFICIAL_QUERY_SCORE.json`, its `seed09_20260909_seedfix1` sibling, and each treatment's `HOST_FINAL_SCORE.json` (`query_top2_hits` and `query_count`). The older `official_top2_points` field in those receipts is a task-macro diagnostic, not the competition denominator.

The preload extension started automatically atUnix1789021116.591119, with controller1701935, roughlyten seconds after the repeat stopped. It retains the first-candidate architecture and adds only initial training/workspace context. A separate training-ranked partial-candidate salvage pilot is being prepared to preserve the strict main answer and fill duplicate/missing second attempts without moremodel calls or querylabel feedback.

Reports were emailed with highlighted score-time charts: seed10 message1a089eee77fb86f0; seed09 message1a089f9e8786898a. Full receipts are under each eval_out run directory and immutable8T archives. The pure nowrite6 preload variant was prepared but neverdispatched; it is not an experimental result.
