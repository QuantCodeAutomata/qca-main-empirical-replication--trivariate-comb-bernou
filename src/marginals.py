"""
IFM Stage 1: Comb-Bernoulli marginal parameter estimation.

Comb-Bernoulli CDF: F_i(x) = (1-p_i)*1_{x>=0} + p_i*Phi((log(x)-mu_i)/sigma_i)*1_{x>0}
Marginal density: f_i(x) = (1-p_i)*delta_0(x) + p_i*psi_i(x)*1_{x>0}
where psi_i is lognormal(mu_i, sigma_i^2) PDF.

# Custom — Context7 found no library equivalent for Comb-Bernoulli IFM marginals
"""
import numpy as np
from scipy import stats
from typing import Tuple, NamedTuple

class MarginalParams(NamedTuple):
    """Parameters of a single Comb-Bernoulli marginal."""
    p: float      # Probability of positive claim
    mu: float     # Lognormal location parameter
    sigma: float  # Lognormal scale parameter

def estimate_marginals(x: np.ndarray) -> MarginalParams:
    """IFM Stage 1: Estimate Comb-Bernoulli marginal parameters.
    
    Args:
        x: Array of daily claim amounts (zeros for no-claim days).
        
    Returns:
        MarginalParams(p, mu, sigma) where:
          - p = fraction of positive observations
          - mu = mean(log(x) | x > 0)
          - sigma = std(log(x) | x > 0) using MLE (divide by n, not n-1)
    """
    n = len(x)
    pos = x[x > 0]
    n_pos = len(pos)
    
    p = n_pos / n
    
    if n_pos == 0:
        return MarginalParams(p=0.0, mu=0.0, sigma=1.0)
    
    log_pos = np.log(pos)
    mu = float(np.mean(log_pos))
    # MLE for sigma: divide by n_pos (not n_pos-1)
    sigma = float(np.sqrt(np.mean((log_pos - mu) ** 2)))
    
    return MarginalParams(p=p, mu=mu, sigma=sigma)

def comb_bernoulli_cdf(x: np.ndarray, params: MarginalParams) -> np.ndarray:
    """Compute CDF values for Comb-Bernoulli distribution.
    
    F_i(x) = (1-p) for x == 0 (probability mass at zero)
    F_i(x) = (1-p) + p * Phi((log(x) - mu) / sigma) for x > 0
    
    These are the 'u' values used for copula construction.
    
    Args:
        x: Array of observations (zeros allowed).
        params: MarginalParams(p, mu, sigma).
        
    Returns:
        Array of CDF values in (0, 1), clipped away from 0 and 1.
    """
    p, mu, sigma = params.p, params.mu, params.sigma
    u = np.where(
        x <= 0,
        1.0 - p,
        (1.0 - p) + p * stats.norm.cdf((np.log(np.where(x > 0, x, 1.0)) - mu) / sigma)
    )
    # Clip away from 0 and 1 for numerical stability in Phi^{-1}
    u = np.clip(u, 1e-10, 1.0 - 1e-10)
    return u

def lognormal_logpdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Compute lognormal log-PDF for positive values.
    
    log psi(x; mu, sigma) = -log(x) - log(sigma) - 0.5*log(2*pi) - (log(x)-mu)^2/(2*sigma^2)
    
    Args:
        x: Array of positive claim amounts.
        mu: Lognormal location parameter.
        sigma: Lognormal scale parameter.
        
    Returns:
        Array of log-PDF values. Only valid for x > 0.
    """
    log_x = np.log(x)
    return -log_x - np.log(sigma) - 0.5 * np.log(2 * np.pi) - 0.5 * ((log_x - mu) / sigma) ** 2

def fit_all_marginals(panel_values: np.ndarray) -> list:
    """Fit Comb-Bernoulli marginals for all d dimensions.
    
    Args:
        panel_values: Array of shape (n, d) with daily claim amounts.
        
    Returns:
        List of d MarginalParams.
    """
    d = panel_values.shape[1]
    return [estimate_marginals(panel_values[:, i]) for i in range(d)]
