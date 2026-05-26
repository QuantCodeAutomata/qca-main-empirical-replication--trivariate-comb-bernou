# Trivariate Comb-Bernoulli Model — Danish Fire Claims Replication

Reproduces the primary empirical results from the paper:

> **Comb-Bernoulli Models for Sparse Multivariate Insurance Claims**
> Tables 1–5 (trivariate model) and Table 8 (bivariate robustness check)

## Dataset

Danish fire insurance daily claims (1980–1990), three categories:

| Category | Non-zero days |
|----------|--------------|
| Building | 1 541 |
| Contents | 1 363 |
| Profits  |   561 |

4 018 balanced daily observations, amounts in **millions DKK**.

## Model

**Comb-Bernoulli marginal** for each component *i*:

```
F_i(x; p_i) = (1−p_i) · 1{x≥0} + p_i · Ψ_i(x; θ_i) · 1{x>0}
```

Positive-severity distribution: lognormal with parameters (μᵢ, σᵢ).

**Gaussian copula** C(u; R) = Φ₃(Φ⁻¹(u₁), Φ⁻¹(u₂), Φ⁻¹(u₃); R).

**IFM estimation**:
- Stage 1 — MLE for each marginal independently.
- Stage 2 — Maximise the active-set Comb-Bernoulli copula log-likelihood over the
  correlation matrix R, using the closed-form Gaussian mixed-partial formula.

**Bootstrap** — B = 1 000 parametric replicates for 95 % CIs.

## Repository layout

```
data/           raw and processed Danish fire data
src/
  data_loader.py      load & validate 4018-day panel
  marginals.py        IFM Stage 1 (p, μ, σ)
  gaussian_copula.py  Gaussian mixed-partial likelihood
  ifm_optimizer.py    IFM Stage 2 optimisation
  bootstrap.py        parametric bootstrap
  simulator.py        Comb-Bernoulli simulation
  visualize.py        figures
exp/
  run_exp1.py         Experiment 1 (trivariate)
  run_exp4.py         Experiment 4 (bivariate comparison)
  run_all.py          run both experiments
tests/              pytest unit tests (20 tests)
results/            metrics, figures, RESULTS.md
```

## Usage

```bash
# install dependencies (all already in requirements if applicable)
python exp/run_all.py           # full experiment, ~12 min with B=1000
pytest tests/ -v                # 20 tests
```

## Key results

| Parameter | Estimate | 95 % CI | Paper |
|-----------|----------|---------|-------|
| ρ₁₂ Build–Contents | 0.761 | [0.741, 0.781] | 0.761 [0.739, 0.783] |
| ρ₁₃ Build–Profits  | 0.669 | [0.637, 0.699] | 0.667 [0.629, 0.699] |
| ρ₂₃ Cont–Profits   | 0.787 | [0.761, 0.809] | 0.789 [0.757, 0.813] |

See [`results/RESULTS.md`](results/RESULTS.md) for full tables and figures.
