"""
Experiment 4: Bivariate vs Trivariate Comb-Bernoulli comparison.
Reproduces Table 8 of the paper.

Fits three independent bivariate Comb-Bernoulli models:
- Building-Contents (BC)
- Building-Profits  (BP)
- Contents-Profits  (CP)

Compares pairwise rho estimates to trivariate model estimates from exp1.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from src.data_loader import load_danish_panel
from src.marginals import estimate_marginals
from src.ifm_optimizer import fit_bivariate_copula
from src.bootstrap import bootstrap_bivariate

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_bivariate_pair(
    x1: np.ndarray, x2: np.ndarray,
    name: str, B: int = 1000, seed: int = 42
) -> dict:
    """Run full bivariate Comb-Bernoulli estimation for one pair.
    
    Args:
        x1, x2: Daily claim amount arrays for pair.
        name: Pair name for display.
        B: Bootstrap replicates.
        seed: Random seed.
        
    Returns:
        Dictionary with estimates, CIs, and diagnostics.
    """
    data_2d = np.column_stack([x1, x2])
    
    # Stage 1
    mp1 = estimate_marginals(x1)
    mp2 = estimate_marginals(x2)
    marginal_params = [mp1, mp2]
    
    # Stage 2
    rho_hat, ll_val = fit_bivariate_copula(data_2d, marginal_params)
    
    print(f'  {name}: rho={rho_hat:.4f}, LL={ll_val:.2f}')
    
    # Bootstrap
    p_arr = np.array([mp1.p, mp2.p])
    mu_arr = np.array([mp1.mu, mp2.mu])
    sigma_arr = np.array([mp1.sigma, mp2.sigma])
    
    boot_res = bootstrap_bivariate(
        n=len(x1),
        true_p=p_arr,
        true_mu=mu_arr,
        true_sigma=sigma_arr,
        true_rho=rho_hat,
        B=B,
        seed=seed,
        verbose=True,
    )
    
    ci = boot_res['ci_rho']
    print(f'  {name}: 95% CI = [{ci[0]:.4f}, {ci[1]:.4f}]')
    
    return {
        'pair': name,
        'marginals': {
            '1': {'p': float(mp1.p), 'mu': float(mp1.mu), 'sigma': float(mp1.sigma)},
            '2': {'p': float(mp2.p), 'mu': float(mp2.mu), 'sigma': float(mp2.sigma)},
        },
        'rho': float(rho_hat),
        'log_likelihood': float(ll_val),
        'ci_rho': list(ci),
        'n_success': boot_res['n_success'],
        'n_failed': boot_res['n_failed'],
    }

def run_exp4(B: int = 1000, seed: int = 42) -> dict:
    """Run bivariate Comb-Bernoulli fits for all three pairs.
    
    Args:
        B: Number of bootstrap replicates.
        seed: Random seed.
        
    Returns:
        Dictionary with all three pair results.
    """
    print('=' * 70)
    print('Experiment 4: Bivariate Comb-Bernoulli vs Trivariate Fit')
    print('=' * 70)
    
    panel = load_danish_panel()
    B_arr = panel['Building'].values
    C_arr = panel['Contents'].values
    P_arr = panel['Profits'].values
    
    results = {}
    
    print('\nFitting Building-Contents pair...')
    results['BC'] = run_bivariate_pair(B_arr, C_arr, 'BC', B=B, seed=seed)
    
    print('\nFitting Building-Profits pair...')
    results['BP'] = run_bivariate_pair(B_arr, P_arr, 'BP', B=B, seed=seed+1)
    
    print('\nFitting Contents-Profits pair...')
    results['CP'] = run_bivariate_pair(C_arr, P_arr, 'CP', B=B, seed=seed+2)
    
    # Load trivariate results for comparison
    tri_path = os.path.join(RESULTS_DIR, 'exp1_results.json')
    tri_rho = None
    if os.path.exists(tri_path):
        with open(tri_path) as f:
            tri_res = json.load(f)
        tri_rho = tri_res['copula']
    
    # Print Table 8
    print('\n   Table 8: Bivariate vs Trivariate Gaussian Copula Estimates')
    print(f'   {"Pair":<10} {"Bivariate rho":>15} {"95% CI":>20} {"Trivariate rho":>16}')
    print('   ' + '-' * 65)
    for pair_key, pair_name, tri_key in [
        ('BC', 'Build-Content', 'rho_12'),
        ('BP', 'Build-Profits', 'rho_13'),
        ('CP', 'Cont-Profits', 'rho_23'),
    ]:
        r = results[pair_key]
        ci = r['ci_rho']
        tri_r = tri_rho[tri_key] if tri_rho else float('nan')
        print(f'   {pair_name:<10} {r["rho"]:>15.4f} [{ci[0]:.4f},{ci[1]:.4f}] {tri_r:>16.4f}')
    
    # Save results
    out = {'experiment': 'exp4', 'pairs': results}
    out_path = os.path.join(RESULTS_DIR, 'exp4_results.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nResults saved to {out_path}')
    
    return out

if __name__ == '__main__':
    results = run_exp4(B=1000, seed=42)
