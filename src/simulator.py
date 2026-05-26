"""
Comb-Bernoulli simulation via Gaussian copula inverse transform.

Simulates from the fitted Comb-Bernoulli model:
  Z ~ N(0, R)  =>  U_i = Phi(Z_i)
  X_i = 0           if U_i <= 1 - p_i
  X_i = exp(mu_i + sigma_i * Phi^{-1}((U_i - (1-p_i)) / p_i))  otherwise

# Custom — Context7 found no library equivalent for Comb-Bernoulli simulation
"""
import numpy as np
from scipy import stats
from typing import List, Optional
from src.marginals import MarginalParams

def simulate_comb_bernoulli(
    n: int,
    marginal_params: List[MarginalParams],
    R: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Simulate from Comb-Bernoulli model with Gaussian copula.
    
    Args:
        n: Number of observations to simulate.
        marginal_params: List of d MarginalParams (p, mu, sigma).
        R: d x d correlation matrix for Gaussian copula.
        rng: Random number generator. Creates default if None.
        
    Returns:
        Array of shape (n, d) with simulated claims (zeros for no-claim days).
    """
    if rng is None:
        rng = np.random.default_rng()
    
    d = len(marginal_params)
    
    # Draw correlated standard normals
    # Z ~ N(0, R)
    L = np.linalg.cholesky(R)
    Z_iid = rng.standard_normal((n, d))
    Z = Z_iid @ L.T  # shape (n, d)
    
    # Transform to uniforms
    U = stats.norm.cdf(Z)  # shape (n, d)
    
    # Apply Comb-Bernoulli inverse transform
    X = np.zeros((n, d))
    for i, params in enumerate(marginal_params):
        p, mu, sigma = params.p, params.mu, params.sigma
        u_i = U[:, i]
        
        # Threshold: if U_i > 1-p, then positive claim
        positive_mask = u_i > (1.0 - p)
        
        if positive_mask.any():
            # Map U_i from (1-p, 1) to (0, 1) then apply lognormal quantile
            u_pos = u_i[positive_mask]
            # v = (U_i - (1-p)) / p in (0, 1)
            v = np.clip((u_pos - (1.0 - p)) / p, 1e-12, 1.0 - 1e-12)
            # Lognormal quantile: exp(mu + sigma * Phi^{-1}(v))
            X[positive_mask, i] = np.exp(mu + sigma * stats.norm.ppf(v))
    
    return X

def simulate_3d(
    n: int,
    p: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    R: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Convenience wrapper for trivariate Comb-Bernoulli simulation.
    
    Args:
        n: Number of observations.
        p: Array of 3 occurrence probabilities.
        mu: Array of 3 lognormal location parameters.
        sigma: Array of 3 lognormal scale parameters.
        R: 3x3 correlation matrix.
        rng: Random generator.
        
    Returns:
        Array of shape (n, 3).
    """
    params = [MarginalParams(p=p[i], mu=mu[i], sigma=sigma[i]) for i in range(3)]
    return simulate_comb_bernoulli(n, params, R, rng)

def simulate_2d(
    n: int,
    p: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    rho: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Convenience wrapper for bivariate Comb-Bernoulli simulation.
    
    Args:
        n: Number of observations.
        p: Array of 2 occurrence probabilities.
        mu: Array of 2 lognormal location parameters.
        sigma: Array of 2 lognormal scale parameters.
        rho: Scalar correlation.
        rng: Random generator.
        
    Returns:
        Array of shape (n, 2).
    """
    R = np.array([[1.0, rho], [rho, 1.0]])
    params = [MarginalParams(p=p[i], mu=mu[i], sigma=sigma[i]) for i in range(2)]
    return simulate_comb_bernoulli(n, params, R, rng)
