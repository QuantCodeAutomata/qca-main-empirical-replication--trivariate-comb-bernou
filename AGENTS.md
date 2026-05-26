# Danish Fire Insurance — Comb-Bernoulli Model (AGENTS.md)

## Project Overview
Implements a multivariate Comb-Bernoulli copula model for Danish fire insurance data.
IFM (Inference Functions for Margins) two-stage approach:
- Stage 1: estimate Comb-Bernoulli marginals per dimension
- Stage 2: fit Gaussian copula on pseudo-observations

## Dataset: `danishmulti` from CASdatasets R package
- **Source**: `https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/danishmulti.rda`
- Raw file: `data/danishmulti_raw.csv` (individual claim-level records)
- Processed: `data/danish_daily_panel.csv` — daily panel, 4018 rows × 3 cols
- Date range: 1980-01-01 to 1990-12-31 (complete, zero-filled for no-claim days)
- Columns: `Building`, `Contents`, `Profits` — amounts in millions DKK

## Ground-truth counts (paper Tables 1-3)
| Statistic | Value |
|-----------|-------|
| n_obs | 4018 |
| nonzero_B | 1541 |
| nonzero_C | 1363 |
| nonzero_P | 561 |
| BC_nojump (~B & ~C) | 2373 |
| BC_cojump (B & C) | 1259 |
| BP_nojump (~B & ~P) | 2435 |
| BP_cojump (B & P) | 519 |
| CP_nojump (~C & ~P) | 2650 |
| CP_cojump (C & P) | 556 |
| tri_nojump (~B & ~C & ~P) | 2373 |
| tri_alljump (B & C & P) | 514 |

## Key Design Decisions
- **Comb-Bernoulli CDF**: F(x) = (1−p) at x=0; (1−p) + p·Φ((log x − μ)/σ) for x>0
- **MLE sigma**: `np.sqrt(np.mean((log_pos − mu)**2))` — divide by n, not n−1
- **CDF clipping**: clip u to [1e-10, 1−1e-10] for Φ⁻¹ numerical stability
- `MarginalParams` is a `NamedTuple` (p, mu, sigma)

## Directory Layout
```
data/
  download_data.py       # downloads danishmulti.rda, builds daily panel CSV
  danish_daily_panel.csv # generated: 4018×3 daily panel
  danishmulti_raw.csv    # generated: raw individual claims
src/
  data_loader.py         # load_danish_panel(), validate_counts(), get_positive_severities()
  marginals.py           # MarginalParams, estimate_marginals(), comb_bernoulli_cdf(),
                         # lognormal_logpdf(), fit_all_marginals()
exp/                     # experiment scripts
tests/                   # unit tests
results/                 # output artifacts
```

## Gaussian Copula / IFM Stage 2 (src/gaussian_copula.py, src/ifm_optimizer.py)

### gaussian_copula.py — Lemma 3.1
`gaussian_mixed_partial_log(z, active, R)` computes the log mixed partial of the
Gaussian copula for a single observation.  Active set S = {i : x_i > 0}.

```
log[∂^|S| C / ∏_{i∈S} ∂u_i]
  = log φ_{|S|}(z_S; R_SS) − log φ_{|S|}(z_S; I)
  + log Φ_{|T|}(z_T − R_TS·R_SS⁻¹·z_S;  R_TT − R_TS·R_SS⁻¹·R_ST)
```

Special cases (all verified):
- S = ∅  → `log Φ_3(z; R)`
- S = {all} → `0.5(zᵀz − zᵀR⁻¹z) − 0.5 log|R|`
- singleton / pair → Schur-complement conditioning

Numerical guards: Schur complement symmetrised (`0.5*(M+Mᵀ)`); `is_positive_definite`
via `eigvalsh`; `_mvn_logpdf_zero_mean` returns `−1e10` on non-PD input.

### ifm_optimizer.py — IFM Stage 2
- `compute_u_matrix`: applies `comb_bernoulli_cdf` to each column.
- `copula_loglik_3d` / `copula_loglik_2d`: full active-set log-likelihood.
  Per-obs: `gaussian_mixed_partial_log + Σ_{i∈S}[log p_i + log ψ_i(x_i)]`
- `fit_trivariate_copula`: L-BFGS-B over (ρ₁₂,ρ₁₃,ρ₂₃) with 4 restarts.
- `fit_bivariate_copula`: L-BFGS-B over scalar ρ with 5 restarts.
- `z` clipped to `[−8, 8]` after `Φ⁻¹` transform; PD check before every eval.

### marginals.py additions
- `MarginalParams` is a `@dataclass` (p, mu, sigma).
- `comb_bernoulli_cdf`: clips output to `(1e-12, 1−1e-12)`.
- `lognormal_logpdf(x, mu, sigma)` → array, delegates to `scipy.stats.lognorm`.
- `estimate_marginals(col)`: p = fraction positive; mu/sigma = MLE on log(x>0).

## Dependencies
`pyreadr`, `requests`, `numpy`, `scipy`, `pandas` — all pre-installed.

## Fitted Marginal Parameters (reference)
| Dim | p | mu | sigma |
|-----|---|-----|-------|
| Building | 0.3835 | 0.5508 | 0.8067 |
| Contents | 0.3392 | −0.2069 | 1.3003 |
| Profits | 0.1396 | −1.1869 | 1.4333 |

## Simulator (src/simulator.py)

### Algorithm — inverse-transform via Gaussian copula
1. Cholesky: `L = chol(R)`, draw `Z_iid ~ N(0,I)`, then `Z = Z_iid @ L.T`.
2. Transform: `U = Φ(Z)` (element-wise standard-normal CDF).
3. For each dimension i:
   - If `U_i <= 1 - p_i` → `X_i = 0`
   - Else `v = clip((U_i − (1−p_i)) / p_i, 1e-12, 1−1e-12)`, `X_i = exp(μ_i + σ_i·Φ⁻¹(v))`

### Exports
- `simulate_comb_bernoulli(n, marginal_params, R, rng)` → `(n, d)`
- `simulate_3d(n, p, mu, sigma, R, rng)` → `(n, 3)` (convenience wrapper)
- `simulate_2d(n, p, mu, sigma, rho, rng)` → `(n, 2)` (builds 2×2 R internally)

## Bootstrap (src/bootstrap.py)

### Algorithm — parametric bootstrap
For each of B replicates:
1. Simulate n obs from fitted model via `simulate_comb_bernoulli`.
2. Stage 1: re-estimate marginals with `estimate_marginals` per column.
3. Stage 2: re-estimate copula correlations with `fit_trivariate_copula` / `fit_bivariate_copula`,
   warm-started from the true fitted values.
4. Collect parameter estimates; failures (optimizer exceptions) are counted in `n_failed`.
5. CI = `[percentile(2.5), percentile(97.5)]` over the B successful replicates.

### Exports
- `bootstrap_trivariate(n, true_p, true_mu, true_sigma, true_R, B, seed, verbose)` → Dict
  Keys: `rho_12/13/23` (arrays), `p/mu/sigma` ((B,3) arrays),
        `ci_rho_12/13/23` (tuples), `n_failed`, `n_success`.
- `bootstrap_bivariate(n, true_p, true_mu, true_sigma, true_rho, B, seed, verbose)` → Dict
  Keys: `rho` (array), `ci_rho` (tuple), `n_failed`, `n_success`.
