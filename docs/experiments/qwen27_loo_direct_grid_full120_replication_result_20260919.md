# Qwen-27B LOO direct-grid full120 replication

The second full120 sample completed in 132.0 generation seconds and reproduced the same three exact held-out training predictions overall. Across all 120 tasks, pixel scores had Pearson correlation **0.751**, Spearman correlation **0.791**, mean absolute difference **0.137**, and 89.2% agreement at the exploratory 0.8 cutoff.

On the historical public30 calibration subset, the two full120 samples averaged to AUC **0.627** (exact one-sided permutation p=0.1285). Including the earlier public30 sample gave AUC **0.660** (p=0.0793).

**Decision:** freeze the two-sample mean as a prospective OpenCode priority feature, charge screening to the treatment clock, and reserve at least 20% of admissions for lower-ranked tasks. The historical association is not a prospective score claim.
