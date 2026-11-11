# ARC-2 research loop — 2026-10-07 01:56 UTC

## For the Boss
The check run on easy practice puzzles worked: the untrained model solved most of them, and every answer the checker approved was right. So the machinery is sound and a weak result on the real puzzles can be blamed on the model, not the plumbing. Next up is the same test on the hard evaluation puzzles, which is the one that tells us whether fine-tuning is worth it.

## Detail
- X2 done: 6/10 train puzzles solved, precision of accepted 1.0, 2 timeouts at 0 tokens (first two launched; likely start-up stall, check LM Studio load/log).
- Mean about 4900 s per input at parallel 2, so 10 eval puzzles is already a long night; 20 would not fit.
- X1 and X3 stay parked (superseded by the Kaggle 27B entry). Queued: X4 (eval, n 10, 3 rounds) and X5 (same puzzles, 5 rounds).
- Needs a person: nothing yet; revisit after X4 (if it solves any or precision stays high, fine-tune / hybrid notebook becomes the call).
