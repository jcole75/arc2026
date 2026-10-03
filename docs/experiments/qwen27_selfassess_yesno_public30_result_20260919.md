# Strict YES/NO solvability screen result

The screen completed 960/960 valid votes: 30 tasks, eight justified D4 views, and four temperature samples per view. It used no query answers and was scored retrospectively against four historical OpenCode runs.

The apparent ever-solved separation is weak: AUC 0.696 with permutation p=0.151. The goal-aligned target is solved in at least two historical runs with median successful task time no greater than the stated 1,200-second budget. Only five tasks qualify, and the YES-vote ranking has AUC 0.462 with permutation p=0.605. More repeated-run measures agree: vote fraction has Spearman rho -0.120 with conditional task solve rate (p=0.726), rho 0.048 with conditional output accuracy (p=0.412), and rho -0.043 with solve exposure count. Calibration is non-monotonic.

Decision: do not use these votes to order or exclude competition tasks, and do not spend a prospective routing run on this exact prompt. The cheap self-forecast does not reliably identify tasks that OpenCode solves per unit of admitted compute. Preserve the result as evidence against this formulation; a future screen requires a different observable signal and a preregistered independent target.
