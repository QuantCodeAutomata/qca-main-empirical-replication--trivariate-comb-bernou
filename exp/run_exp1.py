"""
Experiment 1: Trivariate Comb-Bernoulli model fit to Danish fire insurance data.
Reproduces Tables 1-5 of the paper.

Pipeline:
1. Load and validate Danish daily panel (4018 observations)
2. Stage 1 IFM: estimate marginal parameters (p, mu, sigma) per category
3. Stage 2 IFM: estimate Gaussian copula correlations (rho_12, rho_13, rho_23)
4. Parametric bootstrap B=1000 for 95% CIs
5. Save results to results/exp1_results.json and print paper-style tables
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from src.data_loader import load_danish_panel, validate_counts, get_positive_severities
from src.marginals import estimate_marginals, fit_all_marginals
from src.ifm_optimizer import fit_trivariate_copula, compute_u_matrix
from src.gaussian_copula import correlation_matrix_from_params
from src.bootstrap import bootstrap_trivariate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_exp1(B: int = 1000, seed: int = 42) -> dict:
    """Run full trivariate Comb-Bernoulli estimation experiment.
    
    Args:
        B: Number of bootstrap replicates.
        seed: Random seed.
        
    Returns:
        Dictionary with all results.
    """
    print('=' * 70)
    print('Experiment 1: Trivariate Comb-Bernoulli Model — Danish Fire Data')
    print('=' * 70)
    
    # Load data
    print('\n1. Loading and validating data...')
    panel = load_danish_panel()
    counts = validate_counts(panel)
    print(f'   Observations: {counts["n_obs"]} (expected 4018)')
    print(f'   Non-zero Building: {counts["nonzero_B"]} (expected 1541)')
    print(f'   Non-zero Contents: {counts["nonzero_C"]} (expected 1363)')
    print(f'   Non-zero Profits:  {counts["nonzero_P"]} (expected 561)')
    
    data = panel[['Building', 'Contents', 'Profits']].values
    
    # Stage 1: Marginal estimation
    print('\n2. Stage 1 IFM: Marginal estimation...')
    marginal_params = fit_all_marginals(data)
    names = ['Building', 'Contents', 'Profits']
    
    print('\n   Table 4: Marginal Parameter Estimates')
    print(f'   {"Category":<12} {"p":>8} {"mu":>8} {"sigma":>8}')
    print('   ' + '-' * 40)
    for name, mp in zip(names, marginal_params):
        print(f'   {name:<12} {mp.p:>8.4f} {mp.mu:>8.4f} {mp.sigma:>8.4f}')
    
    # Stage 2: Copula estimation
    print('\n3. Stage 2 IFM: Gaussian copula estimation...')
    t0 = time.time()
    rho_est, ll_val = fit_trivariate_copula(data, marginal_params)
    t1 = time.time()
    rho_12_hat, rho_13_hat, rho_23_hat = rho_est
    print(f'   Optimization time: {t1-t0:.1f}s')
    print(f'   Log-likelihood: {ll_val:.4f}')
    print(f'   rho_12 (Building-Contents): {rho_12_hat:.4f} (target ~0.761)')
    print(f'   rho_13 (Building-Profits):  {rho_13_hat:.4f} (target ~0.667)')
    print(f'   rho_23 (Contents-Profits):  {rho_23_hat:.4f} (target ~0.789)')
    
    R_hat = correlation_matrix_from_params(rho_12_hat, rho_13_hat, rho_23_hat)
    
    # Bootstrap
    print(f'\n4. Parametric bootstrap (B={B})...')
    t0 = time.time()
    p_arr = np.array([mp.p for mp in marginal_params])
    mu_arr = np.array([mp.mu for mp in marginal_params])
    sigma_arr = np.array([mp.sigma for mp in marginal_params])
    
    boot_results = bootstrap_trivariate(
        n=len(data),
        true_p=p_arr,
        true_mu=mu_arr,
        true_sigma=sigma_arr,
        true_R=R_hat,
        B=B,
        seed=seed,
        verbose=True,
    )
    t1 = time.time()
    print(f'   Bootstrap time: {t1-t0:.1f}s')
    print(f'   Successful replicates: {boot_results["n_success"]}/{B}')
    
    ci12 = boot_results['ci_rho_12']
    ci13 = boot_results['ci_rho_13']
    ci23 = boot_results['ci_rho_23']
    
    print('\n   Table 5: Gaussian Copula Correlations and 95% Bootstrap CIs')
    print(f'   {"Parameter":<25} {"Estimate":>10} {"CI 2.5%":>10} {"CI 97.5%":>10}')
    print('   ' + '-' * 60)
    print(f'   {"rho_12 (Building-Contents)":<25} {rho_12_hat:>10.4f} {ci12[0]:>10.4f} {ci12[1]:>10.4f}')
    print(f'   {"rho_13 (Building-Profits)":<25} {rho_13_hat:>10.4f} {ci13[0]:>10.4f} {ci13[1]:>10.4f}')
    print(f'   {"rho_23 (Contents-Profits)":<25} {rho_23_hat:>10.4f} {ci23[0]:>10.4f} {ci23[1]:>10.4f}')
    
    # Collect results
    results = {
        'experiment': 'exp1',
        'counts': counts,
        'marginals': {
            'Building': {'p': marginal_params[0].p, 'mu': marginal_params[0].mu, 'sigma': marginal_params[0].sigma},
            'Contents': {'p': marginal_params[1].p, 'mu': marginal_params[1].mu, 'sigma': marginal_params[1].sigma},
            'Profits':  {'p': marginal_params[2].p, 'mu': marginal_params[2].mu, 'sigma': marginal_params[2].sigma},
        },
        'copula': {
            'rho_12': float(rho_12_hat),
            'rho_13': float(rho_13_hat),
            'rho_23': float(rho_23_hat),
            'log_likelihood': float(ll_val),
        },
        'bootstrap': {
            'B': B,
            'n_success': boot_results['n_success'],
            'n_failed': boot_results['n_failed'],
            'ci_rho_12': list(ci12),
            'ci_rho_13': list(ci13),
            'ci_rho_23': list(ci23),
            'ci_excludes_zero_12': bool(ci12[0] > 0),
            'ci_excludes_zero_13': bool(ci13[0] > 0),
            'ci_excludes_zero_23': bool(ci23[0] > 0),
        },
    }
    
    # Save to JSON
    out_path = os.path.join(RESULTS_DIR, 'exp1_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved to {out_path}')
    
    return results

if __name__ == '__main__':
    results = run_exp1(B=1000, seed=42)
