# Scaling-Aware Budget Allocation for Pretraining, AIRV, and TTFT (with a TTT-only Phase)

## Abstract

We study how to allocate a fixed compute budget across (i) **pretraining** a base model, (ii) **AIRV**—**A**ugment, **I**nference, **R**everse-augmentation, **V**ote—at inference, and (iii) **TTFT** (test-time fine-tuning). We introduce a five-phase evaluation protocol that adds a **TTT-only** ablation (TTFT without AIRV) to separate effects cleanly. We model base performance with standard power-law scaling and treat AIRV/TTFT as concave, monotone gains that cost per-item compute. The objective is a single compute-constrained program that selects model size and pretraining tokens (global spend) and per-item AIRV/TTFT budgets (local spend) to maximize task solves (or minimize final loss).

---

## 1. Problem Statement

Given a total compute budget $C$ across $M$ evaluation items, choose:

* **Global choices**: model non-embedding parameters $N$ and pretraining tokens $T$.
* **Local choices (per item)**: number of AIRV augmentations $k$ and TTFT budget $t$ (steps or tokens).

**Goal:** maximize expected solves (or minimize post-inference loss) under compute matching.

---

## 2. Phases (standardized sequence)

1. **Pretrain** → produce base model/checkpoint.
2. **Zero-shot** (no AIRV, no TTFT) → baseline.
3. **AIRV-only** (k>0, t=0) → consensus gain from augmentation & voting.
4. **TTT-only** (k=0, t>0) → adaptation gain without consensus smoothing.
5. **TTT+AIRV** (k>0, t>0) → joint effects and possible synergy.

This ordering lets you estimate additive gains and interaction:

$$
\Delta_A = \mathrm{score}(\text{AIRV}) - \mathrm{score}(\text{ZS}),\quad
\Delta_T = \mathrm{score}(\text{TTT}) - \mathrm{score}(\text{ZS}),\quad
s_{\text{int}} = \mathrm{score}(\text{TTT+AIRV}) - \mathrm{score}(\text{ZS}) - \Delta_A - \Delta_T.
$$

---

## 3. Key Variables & Accounting

### Model & data (global)

* $N$: **non-embedding** parameter count (log embedding params separately).
* $T$ (or $D$): pretraining tokens (or unique tokens).
* $n_{\text{ctx}}$: effective context length (for throughput/compute normalization).

### Per-item (local)

* $k$: AIRV augmentations (rotations/flips/color maps as applicable).
* $t$: TTFT budget (steps or tokens).
* Decode knobs (beam size, temperature) held fixed across phases unless explicitly ablated.

### Compute model

* **Pretraining compute**: $C_{\text{pre}}(N,T) \approx \kappa_{\text{pre}}\,N\,T$ (frontier-style).
* **Per-item compute**:

  $$
  C_{\text{item}}(k,t) \approx c_0 \;+\; \kappa_{\text{dec}}\,k \;+\; \kappa_{\text{ttt}}\,t.
  $$
* **Total**: $ C_{\text{tot}} = C_{\text{pre}} + M \cdot C_{\text{item}}(k,t) \le C.$

---

## 4. Performance Models

### Base loss (pretraining scaling)

$$
L_{\text{base}}(N,T) \;=\; L_\infty \;+\; a_N N^{-\alpha} \;+\; a_T T^{-\beta},
$$

with $\alpha,\beta>0$ fit from a few pretraining points.

### AIRV gain (consensus from augs/voting; concave)

$$
g_{\text{airv}}(k) \;=\; s_A \Big(1 - \big(1+\tfrac{k}{\kappa_A}\big)^{-\nu_A}\Big),\quad s_A,\kappa_A,\nu_A>0.
$$

### TTFT gain (per-item adaptation; concave)

$$
g_{\text{ttt}}(t) \;=\; s_T \Big(1 - \big(1+\tfrac{t}{\kappa_T}\big)^{-\nu_T}\Big),\quad s_T,\kappa_T,\nu_T>0.
$$

### Interaction (optional, if needed)

Empirically TTFT and AIRV can be slightly synergistic; include a small supermodular term:

$$
g_{\text{int}}(k,t) \;=\; \gamma\;\frac{g_{\text{airv}}(k)\,g_{\text{ttt}}(t)}{s_A s_T},\quad \gamma\ge 0.
$$

---

## 5. The Objective (one equation)

### Loss minimization under a global budget

$$
\begin{aligned}
\min_{N,T,k,t}\quad&
\underbrace{L_{\text{base}}(N,T)}_{\text{pretraining}}
-\underbrace{\Big[g_{\text{airv}}(k)+g_{\text{ttt}}(t)+g_{\text{int}}(k,t)\Big]}_{\text{test-time gains}}\\
\text{s.t.}\quad&
C_{\text{pre}}(N,T) + M\!\left[c_0 + \kappa_{\text{dec}}k + \kappa_{\text{ttt}}t\right] \;\le\; C,\\
& 0\le k\le k_{\max},\quad 0\le t\le t_{\max}.
\end{aligned}
$$

### Equivalent solves-maximization

Calibrate a link $p_{\text{solve}}=\sigma\!\big(\theta_0 - L_{\text{base}} + g_{\text{airv}}+g_{\text{ttt}}+g_{\text{int}}\big)$ and maximize $M\,p_{\text{solve}}$ under the same constraint.

**Interpretation:** $(N,T)$ spend your **global** compute to create capability; $(k,t)$ spend your **local** per-item compute to exploit that capability via consensus (AIRV) and adaptation (TTFT). The **TTT-only phase** isolates $g_{\text{ttt}}(t)$; **AIRV-only** isolates $g_{\text{airv}}(k)$; **TTT+AIRV** reveals $\gamma$.

---

## 6. Fitting & Use

1. **Fit** $\alpha,\beta$ from a handful of pretraining points (log $N,T,L_{\text{base}}$).
2. **Sweep small** $k$ and $t$ in AIRV-only and TTT-only to fit $s_A,\kappa_A,\nu_A$ and $s_T,\kappa_T,\nu_T$.
3. **Estimate** $\gamma$ from the TTT+AIRV phase vs the sum of individual gains.
4. **Optimize** the single program above to pick $(N,T,k,t)$ for a given $C$ and $M$.
5. **Report** deltas across phases and **compute share** by phase to ensure compute matching.

---

## 7. What to Log (minimum to make this operational)

* $N$ (non-embedding), embedding params separately; $T$ (or $D$), $n_{\text{ctx}}$.
* Per-phase compute: $C_{\text{pre}}$, $c_0$, $\kappa_{\text{dec}}k$, $\kappa_{\text{ttt}}t$, device-hours, tokens/s.
* Phase outcomes: losses/solve-rates; $\Delta_A$, $\Delta_T$, $s_{\text{int}}$.
* AIRV telemetry: $k$, vote entropy/consensus ratio.
* TTFT telemetry: $t$, step/time, TTFT train-loss first/last (or proxy).
* Seeds, commit SHA, decode knobs (for parity).

---

## 8. Practical Policy

* **Pick $(N,T)$ on the compute-efficient frontier** from your pretraining fits, then allocate **remaining budget** across $k$ and $t$ to equalize **per-unit-compute marginal gains**:

$$
\frac{\partial g_{\text{airv}}}{\partial k}\Big/\kappa_{\text{dec}}
\;\approx\;
\frac{\partial g_{\text{ttt}}}{\partial t}\Big/\kappa_{\text{ttt}}.
$$

* Keep decode knobs fixed across zero-shot/AIRV-only/TTT-only to avoid confounds.
* Use the five-phase protocol every time; it gives clean identifiability and reproducible budgeting.
