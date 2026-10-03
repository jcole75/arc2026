# Research basis for the strict YES/NO ARC routing screen

The screen is a cheap empirical test, not an assumed confidence oracle. Kadavath et al., *Language Models (Mostly) Know What They Know* (2022), found that models can predict whether they know an answer, but that this P(IK) signal is less reliably calibrated out of distribution. They also found that self-evaluation improves when the model can consider multiple samples. This supports repeated votes, while warning against interpreting the raw YES fraction as a calibrated solve probability.

Chuang et al., *Learning to Route LLMs with Confidence Tokens* (2025), found that useful routing is distinct from low calibration error and that trained confidence tokens outperform ordinary verbalized confidence. Our untrained YES/NO vote is therefore only a candidate ranking signal. AUC, rank correlation, and top-k capture matter more than treating 75% YES as a literal 75% solve chance.

The 2026 study *Self-Knowledge Without a Self? Learning Calibrated and Model-Agnostic Correctness Predictors from Historical Patterns* reports that historical correctness patterns can outperform pure introspection. We preserve the current screen as a label-safe baseline: historical outcomes are joined only after generation. If it fails, a host-trained lightweight router using visible task features and historical run outcomes is a more grounded successor than prompt-tuning the YES/NO question on this same panel.

Primary sources:

- https://arxiv.org/abs/2207.05221
- https://openreview.net/forum?id=U08mUogGDM
- https://openreview.net/pdf/984687e609731b7b6417e451599d635b13df0ec1.pdf

Decision rule remains the preregistered one: this retrospective result may justify a frozen prospective routing test with at least 20% exploration; it cannot itself change competition allocation.
