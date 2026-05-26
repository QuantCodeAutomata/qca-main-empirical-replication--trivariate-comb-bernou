"""
Tests for marginal estimation module.
"""
import numpy as np
import pytest
from src.marginals import estimate_marginals, comb_bernoulli_cdf, lognormal_logpdf, MarginalParams

def test_estimate_marginals_basic():
    """Test that marginal estimation returns correct p for known data."""
    rng = np.random.default_rng(0)
    # 60% zeros, 40% lognormal(0.5, 0.8)
    n = 5000
    positive_mask = rng.random(n) < 0.4
    x = np.zeros(n)
    x[positive_mask] = np.exp(rng.normal(0.5, 0.8, positive_mask.sum()))
    
    params = estimate_marginals(x)
    assert abs(params.p - 0.4) < 0.03, f'p={params.p} not close to 0.4'
    assert abs(params.mu - 0.5) < 0.05, f'mu={params.mu} not close to 0.5'
    assert abs(params.sigma - 0.8) < 0.05, f'sigma={params.sigma} not close to 0.8'

def test_estimate_marginals_all_zero():
    """Edge case: all observations are zero."""
    x = np.zeros(100)
    params = estimate_marginals(x)
    assert params.p == 0.0

def test_comb_bernoulli_cdf_zero_obs():
    """CDF at zero should equal 1-p."""
    params = MarginalParams(p=0.4, mu=0.0, sigma=1.0)
    u = comb_bernoulli_cdf(np.array([0.0]), params)
    assert abs(u[0] - 0.6) < 1e-8

def test_comb_bernoulli_cdf_range():
    """CDF values should be in (0, 1)."""
    rng = np.random.default_rng(1)
    x = np.concatenate([np.zeros(50), np.exp(rng.normal(0, 1, 50))])
    params = MarginalParams(p=0.5, mu=0.0, sigma=1.0)
    u = comb_bernoulli_cdf(x, params)
    assert np.all(u > 0) and np.all(u < 1)

def test_comb_bernoulli_cdf_monotone():
    """CDF should be non-decreasing for positive values."""
    params = MarginalParams(p=0.4, mu=0.5, sigma=0.8)
    x_pos = np.sort(np.exp(np.linspace(-2, 3, 20)))
    u_pos = comb_bernoulli_cdf(x_pos, params)
    assert np.all(np.diff(u_pos) >= 0)

def test_lognormal_logpdf_known():
    """Test lognormal log-PDF against scipy at known value."""
    from scipy.stats import lognorm
    x = np.array([1.0, 2.0, 5.0])
    mu, sigma = 0.5, 0.8
    expected = lognorm.logpdf(x, s=sigma, scale=np.exp(mu))
    computed = lognormal_logpdf(x, mu, sigma)
    np.testing.assert_allclose(computed, expected, rtol=1e-6)

def test_lognormal_logpdf_negative_values():
    """Lognormal log-PDF should handle the formula correctly."""
    x = np.array([1.0])
    result = lognormal_logpdf(x, mu=0.0, sigma=1.0)
    # At x=1, log(1)=0, so: -0 - log(1) - 0.5*log(2pi) - 0 = -0.5*log(2pi)
    expected = -0.5 * np.log(2 * np.pi)
    assert abs(result[0] - expected) < 1e-10
