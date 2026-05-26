"""
Parametric bootstrap for Comb-Bernoulli model confidence intervals.

For each of B bootstrap replicates:
1. Simulate n observations from fitted model
2. Re-estimate marginals (Stage 1 IFM)
3. Re-estimate copula correlations (Stage 2 IFM)
4. Form 2.5%/97.5% empirical quantile CIs

# Custom — Context7 found no library equivalent for Comb-Bernoulli bootstrap
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from src.marginals import MarginalParams, estimate_marginals
from src.simulator import simulate_comb_bernoulli, simulate_3d, simulate_2d
from src.ifm_optimizer import fit_trivariate_copula, fit_bivariate_copula, compute_u_matrix
from src.gaussian_copula import correlation_matrix_from_params

def bootstrap_trivariate(
    n: int,
    true_p: np.ndarray,
    true_mu: np.ndarray,
    true_sigma: np.ndarray,
    true_R: np.ndarray,
    B: int = 1000,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Parametric bootstrap for trivariate Comb-Bernoulli model.
    
    Args:
        n: Number of observations per bootstrap sample (same as original).
        true_p: Fitted p estimates (3,).
        true_mu: Fitted mu estimates (3,).
        true_sigma: Fitted sigma estimates (3,).
        true_R: Fitted 3x3 correlation matrix.
        B: Number of bootstrap replicates.
        seed: Random seed for reproducibility.
        verbose: Print progress.
        
    Returns:
        Dictionary with keys:
          'rho_12', 'rho_13', 'rho_23': arrays of B bootstrap estimates
          'p', 'mu', 'sigma': arrays of shape (B, 3)
          'ci_rho_12', 'ci_rho_13', 'ci_rho_23': 95% CI tuples
          'n_failed': number of optimization failures
    """
    rng = np.random.default_rng(seed)
    
    rho_12_boot = []
    rho_13_boot = []
    rho_23_boot = []
    p_boot = []
    mu_boot = []
    sigma_boot = []
    n_failed = 0
    
    marginal_params_true = [
        MarginalParams(p=true_p[i], mu=true_mu[i], sigma=true_sigma[i])
        for i in range(3)
    ]
    
    for b in range(B):
        if verbose and b % 100 == 0:
            print(f'  Bootstrap {b}/{B}...')
        
        # Simulate from fitted model
        X_boot = simulate_comb_bernoulli(n, marginal_params_true, true_R, rng)
        
        # Stage 1: re-estimate marginals
        mp_boot = [estimate_marginals(X_boot[:, i]) for i in range(3)]
        
        # Stage 2: re-estimate copula
        try:
            rho_est, _ = fit_trivariate_copula(
                X_boot, mp_boot,
                rho_init=np.array([true_R[0,1], true_R[0,2], true_R[1,2]]),
                skip_grid=True,  # warm-start from truth — no grid needed in bootstrap
            )
            rho_12_boot.append(rho_est[0])
            rho_13_boot.append(rho_est[1])
            rho_23_boot.append(rho_est[2])
            p_boot.append([mp.p for mp in mp_boot])
            mu_boot.append([mp.mu for mp in mp_boot])
            sigma_boot.append([mp.sigma for mp in mp_boot])
        except Exception as e:
            n_failed += 1
            if verbose:
                print(f'    Bootstrap {b} failed: {e}')
    
    if n_failed > 0 and verbose:
        print(f'  {n_failed} bootstrap replicates failed optimization')
    
    rho_12_arr = np.array(rho_12_boot)
    rho_13_arr = np.array(rho_13_boot)
    rho_23_arr = np.array(rho_23_boot)
    
    def ci95(arr: np.ndarray) -> Tuple[float, float]:
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    
    return {
        'rho_12': rho_12_arr,
        'rho_13': rho_13_arr,
        'rho_23': rho_23_arr,
        'p': np.array(p_boot),
        'mu': np.array(mu_boot),
        'sigma': np.array(sigma_boot),
        'ci_rho_12': ci95(rho_12_arr),
        'ci_rho_13': ci95(rho_13_arr),
        'ci_rho_23': ci95(rho_23_arr),
        'n_failed': n_failed,
        'n_success': len(rho_12_boot),
    }

def bootstrap_bivariate(
    n: int,
    true_p: np.ndarray,
    true_mu: np.ndarray,
    true_sigma: np.ndarray,
    true_rho: float,
    B: int = 1000,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Parametric bootstrap for bivariate Comb-Bernoulli model.
    
    Args:
        n: Number of observations per bootstrap sample.
        true_p: Fitted p estimates (2,).
        true_mu: Fitted mu estimates (2,).
        true_sigma: Fitted sigma estimates (2,).
        true_rho: Fitted correlation parameter.
        B: Number of bootstrap replicates.
        seed: Random seed.
        verbose: Print progress.
        
    Returns:
        Dictionary with bootstrap results and 95% CI.
    """
    rng = np.random.default_rng(seed)
    
    rho_boot = []
    n_failed = 0
    
    marginal_params_true = [
        MarginalParams(p=true_p[i], mu=true_mu[i], sigma=true_sigma[i])
        for i in range(2)
    ]
    R_true = np.array([[1.0, true_rho], [true_rho, 1.0]])
    
    for b in range(B):
        if verbose and b % 100 == 0:
            print(f'  Bootstrap {b}/{B}...')
        
        X_boot = simulate_comb_bernoulli(n, marginal_params_true, R_true, rng)
        
        mp_boot = [estimate_marginals(X_boot[:, i]) for i in range(2)]
        
        try:
            rho_est, _ = fit_bivariate_copula(X_boot, mp_boot, rho_init=true_rho, skip_grid=True)
            rho_boot.append(rho_est)
        except Exception as e:
            n_failed += 1
            if verbose:
                print(f'    Bootstrap {b} failed: {e}')
    
    rho_arr = np.array(rho_boot)
    ci = (float(np.percentile(rho_arr, 2.5)), float(np.percentile(rho_arr, 97.5)))
    
    return {
        'rho': rho_arr,
        'ci_rho': ci,
        'n_failed': n_failed,
        'n_success': len(rho_boot),
    }
