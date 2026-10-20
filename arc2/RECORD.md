# ARC-AGI-2 Champion Record

Curated champion timeline — only agents that CI-clear over the prior champion
on the local 120-task public-eval gate. Mirrors `RECORD.md` at the repo root
for Orbit Wars.

Per entry:
- Date + timestamp
- Agent file
- One-line change vs prior champion
- Local eval: mean accuracy + 95% CI vs prior champion
- Pre-Kaggle gate: ConceptARC mean acc (when run)
- Kaggle leaderboard score (when submitted)

---

## (no champion yet — P0 in progress)

Reproduce NVARC's submitted Qwen3-4B + LoRA TTT pipeline locally first;
that becomes the seed champion. Target reproduction score: ~24% on public
eval (within 2 pp of their reported 24.03% on private eval).
