# Prepared successor: direct-code repair on identical public-dev15 candidates

Compare one no-thinking corrected-code response (4096 tokens) against the current full-reasoning repair plus length-triggered finalization. Use the same saved 14 training-only-selected candidates, all original training pairs and expected/actual diagnostic outputs, same task ordering and seed 20260926. Do not choose candidates using query accuracy. No additional completion if direct repair truncates.

This is a paired repair-stage ablation, not a fresh end-to-end leaderboard entry. Charge the inherited search/selection cost when estimating composite policy performance and separately report incremental repair time, startup cost, token usage, truncation, training pass and full 25-query top-2 score. Never present reused-search execution as a fresh single-clock run. Any promising result requires a fresh complete pipeline before promotion.

Implementation: run_arc2_reasoning_repair_selected_v1.py --no-thinking --max-tokens 4096; default reasoning behavior is unchanged. The active run uses a frozen code copy and is unaffected. Prepared only; launch after its generation and cleanup finish. Retain Vast pause and do not launch Kaggle.
