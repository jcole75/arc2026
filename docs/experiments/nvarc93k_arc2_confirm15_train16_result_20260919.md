# NVARC train16 ARC2 confirmation

Clean RTX3090 run exited zero: 2/25 top-2 query outputs, 3462.05 seconds (57.70 minutes), 2.08 outputs/hour. Eight queries had no decoded candidate; all were present in decoding-batch logs and none reached candidate scoring. Thus missing output coverage is not caused by failure to admit those queries. Full denominator remains 25. Do not promote based on the earlier ARC1.5 score.

Evidence: /media/jcole75/8T/arc2026-runs/nvarc93k_arc2_confirm15_train16_20260919/RESULT.json and MISSING_OUTPUT_AUDIT.json.

Decoder code inspection: turbo_dfs accumulates negative log probability and accepts each branch only when score < max_score; MAX_SCORE=None resolves to -log(0.2). Thus this is a cumulative sequence threshold, not a per-token probability cutoff. Missing-output logs do not retain rejected beams, so threshold pruning versus malformed-grid conversion remains unresolved. Test decoder telemetry and threshold changes on development data before another holdout.
