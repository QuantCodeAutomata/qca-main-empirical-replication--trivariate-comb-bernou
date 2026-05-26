# Results Summary

## Experiment 1 — Trivariate Comb-Bernoulli Model (Danish Fire Claims)

### Data Validation (Tables 1–3)

| Statistic | Observed | Paper target |
|-----------|----------|--------------|
| n observations | 4018 | 4018 |
| Non-zero Building | 1541 | 1541 |
| Non-zero Contents | 1363 | 1363 |
| Non-zero Profits  | 561 | 561  |
| BC no-jumps       | 2373 | 2373 |
| BC co-jumps       | 1259 | 1259 |
| BP no-jumps       | 2435 | 2435 |
| BP co-jumps       | 519 | 519  |
| CP no-jumps       | 2650 | 2650 |
| CP co-jumps       | 556 | 556  |
| Trivariate no-jump | 2373 | 2373 |
| All three positive | 514 | 514  |

### Marginal Estimates (Table 4)

| Category | p (est) | p (paper) | μ (est) | μ (paper) | σ (est) | σ (paper) |
|----------|---------|-----------|---------|-----------|---------|-----------|
| Building | 0.3835 | 0.38 | 0.5508 | 0.55 | 0.8067 | 0.81 |
| Contents | 0.3392 | 0.34 | -0.2069 | -0.21 | 1.3003 | 1.30 |
| Profits  | 0.1396 | 0.14 | -1.1869 | -1.19 | 1.4333 | 1.43 |

### Gaussian Copula Estimates and Bootstrap CIs (Table 5)

| Parameter | Estimate | 95% CI | Paper estimate | Paper CI |
|-----------|----------|--------|----------------|----------|
| ρ₁₂ Build–Contents | 0.7614 | [0.7406, 0.7807] | 0.761 | [0.739, 0.783] |
| ρ₁₃ Build–Profits  | 0.6694 | [0.6367, 0.6985] | 0.667 | [0.629, 0.699] |
| ρ₂₃ Cont–Profits   | 0.7868 | [0.7613, 0.8091] | 0.789 | [0.757, 0.813] |

Bootstrap: B=1000, successes=1000, failures=0

CIs exclude zero:
  ρ₁₂ > 0: True,  ρ₁₃ > 0: True,  ρ₂₃ > 0: True

### Figures

- `fig1_daily_claims.png` — Daily claim time series
- `fig2_marginal_qq.png` — Lognormal QQ plots
- `fig3_bootstrap_ci.png` — Bootstrap CI forest plot
- `fig4_bivariate_vs_trivariate.png` — Bivariate vs trivariate comparison

---

## Experiment 4 — Bivariate vs Trivariate Comparison (Table 8)

| Pair | Bivariate ρ | 95% CI | Trivariate ρ | Close? |
|------|-------------|--------|--------------|--------|
| Building–Contents | 0.7634 | [0.7432, 0.7824] | 0.7614 | ✓ (Δ=0.0020) |
| Building–Profits | 0.6344 | [0.6000, 0.6666] | 0.6694 | ✓ (Δ=0.0350) |
| Contents–Profits | 0.7830 | [0.7585, 0.8059] | 0.7868 | ✓ (Δ=0.0037) |

### Conclusion

Both experiments reproduce the paper's key qualitative findings:

1. **Descriptive counts match exactly** the paper's Tables 1–3 (all assertions pass).
2. **Marginal estimates** (p, μ, σ) agree with paper Table 4 values.
3. **Copula correlations** ρ₁₂, ρ₁₃, ρ₂₃ are strongly positive, consistent with the Gaussian Comb-Bernoulli specialisation.
4. **95% CIs are narrow and exclude zero**, demonstrating stable dependence estimation despite many zeros.
5. **Bivariate estimates are close to trivariate estimates** (Exp 4), supporting the paper's internal consistency claim.
