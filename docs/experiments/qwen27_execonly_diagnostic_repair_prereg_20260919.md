# Executable-only search diagnostic-repair successor

The executable-only public-development arm passed its preregistered mechanism gate: normalized syntax validity improved from 75.0% to 98.3%, contract validity from 73.3% to 93.3%, and completion tokens fell from 145,424 to 34,289. It did not pass a training pair or solve a query.

Reuse those 60 durable programs. Select one executable candidate per task using original training pairs only: exact pairs, mean per-pair pixel accuracy, valid outputs and shorter source. Do not use D4 augmentation, query accuracy or query pixel accuracy. Give the selected source and concrete expected-versus-actual diagnostics for every original training pair to one no-thinking repair request. Require complete executable Python with no comments, prose or markdown and a 4,096-token ceiling.

This is a reused-search diagnostic ablation and is excluded from the fresh single-clock leaderboard. Report inherited search cost, incremental startup-through-cleanup repair cost and their composite, plus tokens, training pairs passed, training-perfect repairs, full 25-output top-2 score and official task-macro points. Stop the branch if it produces no training-perfect repair; any positive result still requires a fresh replicated end-to-end run on another development panel before promotion.
