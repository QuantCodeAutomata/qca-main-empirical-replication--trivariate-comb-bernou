"""
Tests for Gaussian copula likelihood module.
"""
import numpy as np
import pytest
from scipy import stats
from src.gaussian_copula import (
    gaussian_mixed_partial_log,
    correlation_matrix_from_params,
    is_positive_definite,
    bivariate_correlation_matrix,
)
from src.marginals import MarginalParams
from src.ifm_optimizer import copula_loglik_2d, copula_loglik_3d, compute_u_matrix

def _make_standard_R():
    return correlation_matrix_from_params(0.6, 0.4, 0.5)

def test_is_positive_definite_valid():
    """Standard correlation matrix should be PD."""
    R = _make_standard_R()
    assert is_positive_definite(R)

def test_is_positive_definite_invalid():
    """Matrix with incompatible off-diagonals should not be PD."""
    # det = 1 + 2*0.9*0.9*(-0.9) - 0.81 - 0.81 - 0.81 = 1 - 1.458 - 2.43 < 0
    R = correlation_matrix_from_params(0.9, 0.9, -0.9)
    assert not is_positive_definite(R)

def test_gaussian_mixed_partial_all_active():
    """All-active case: should equal Gaussian copula log-density."""
    R = np.array([[1.0, 0.6], [0.6, 1.0]])
    u = np.array([0.4, 0.7])
    z = stats.norm.ppf(u)
    active = np.array([True, True])
    
    # Compare to scipy bivariate normal
    log_phi2 = stats.multivariate_normal.logpdf(z, mean=[0,0], cov=R)
    log_phi2_I = stats.multivariate_normal.logpdf(z, mean=[0,0], cov=np.eye(2))
    expected = log_phi2 - log_phi2_I
    computed = gaussian_mixed_partial_log(z, active, R)
    assert abs(computed - expected) < 1e-6

def test_gaussian_mixed_partial_none_active():
    """No-active case: should equal log Phi_d(z; R)."""
    R = np.array([[1.0, 0.5], [0.5, 1.0]])
    z = np.array([-1.0, -1.0])
    active = np.array([False, False])
    
    expected = np.log(stats.multivariate_normal.cdf(z, mean=[0,0], cov=R))
    computed = gaussian_mixed_partial_log(z, active, R)
    assert abs(computed - expected) < 1e-4

def test_copula_loglik_2d_increases_near_truth():
    """Bivariate log-likelihood should peak near the true correlation."""
    rng = np.random.default_rng(42)
    rho_true = 0.7
    # Simulate from bivariate Gaussian copula with Comb-Bernoulli margins
    from src.simulator import simulate_2d
    data = simulate_2d(
        n=500,
        p=np.array([0.5, 0.4]),
        mu=np.array([0.3, -0.2]),
        sigma=np.array([0.9, 1.1]),
        rho=rho_true,
        rng=rng,
    )
    from src.marginals import estimate_marginals
    mp = [estimate_marginals(data[:, i]) for i in range(2)]
    
    lls = [copula_loglik_2d(rho, data, mp) for rho in [0.1, 0.4, 0.7, 0.9]]
    # LL at 0.7 should be higher than at 0.1
    assert lls[2] > lls[0], f'LL at rho=0.7 should exceed rho=0.1: {lls}'

def test_correlation_matrix_symmetry():
    """Correlation matrix should be symmetric."""
    R = correlation_matrix_from_params(0.5, 0.3, 0.6)
    assert np.allclose(R, R.T)
    assert np.allclose(np.diag(R), 1.0)

def test_simulation_recovers_parameters():
    """Simulated data should recover parameters approximately."""
    from src.simulator import simulate_3d
    from src.marginals import estimate_marginals
    from src.ifm_optimizer import fit_trivariate_copula
    
    rng = np.random.default_rng(0)
    p_true = np.array([0.38, 0.34, 0.14])
    mu_true = np.array([0.55, -0.21, -1.19])
    sigma_true = np.array([0.81, 1.30, 1.43])
    R_true = correlation_matrix_from_params(0.761, 0.667, 0.789)
    
    data = simulate_3d(n=2000, p=p_true, mu=mu_true, sigma=sigma_true, R=R_true, rng=rng)
    
    mp = [estimate_marginals(data[:, i]) for i in range(3)]
    for i, (name, p_t, p_e) in enumerate(zip(['B','C','P'], p_true, [m.p for m in mp])):
        assert abs(p_e - p_t) < 0.05, f'{name}: p estimate {p_e:.3f} far from {p_t:.3f}'
