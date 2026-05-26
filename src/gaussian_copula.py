"""
Gaussian copula mixed-partial derivative implementation.
Implements Lemma 3.1 for the Comb-Bernoulli active-set likelihood.

# Custom — Context7 found no library equivalent for Comb-Bernoulli active-set
# mixed-partial Gaussian copula likelihood (paper Lemma 3.1)
"""
import numpy as np
from scipy import stats
from scipy.stats import multivariate_normal
from typing import Optional, Tuple

_LOG2PI = np.log(2 * np.pi)

def _mvn_logpdf_zero_mean(z: np.ndarray, cov: np.ndarray) -> float:
    """Log PDF of multivariate normal N(0, cov) at z.
    
    Uses: -0.5*(k*log(2*pi) + log|cov| + z^T inv(cov) z)
    """
    k = len(z)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return -1e10
    cov_inv = np.linalg.inv(cov)
    quad = float(z @ cov_inv @ z)
    return -0.5 * (k * _LOG2PI + logdet + quad)

def _mvn_logpdf_identity(z: np.ndarray) -> float:
    """Log PDF of standard normal N(0,I) at z."""
    k = len(z)
    return -0.5 * (k * _LOG2PI + float(z @ z))

def gaussian_mixed_partial_log(
    z: np.ndarray,
    active: np.ndarray,  # boolean mask of size d, True = active
    R: np.ndarray,       # d x d correlation matrix
) -> float:
    """Log of the Gaussian copula mixed partial derivative w.r.t. active variables.
    
    Implements Lemma 3.1 of the paper.
    
    For active set S and inactive set T:
    log[ partial^|S| C / prod_{i in S} partial u_i ]
    = log phi_{|S|}(z_S; R_SS) - log phi_{|S|}(z_S; I_S)
      + log Phi_{|T|}(z_T - R_TS @ inv(R_SS) @ z_S; R_TT - R_TS @ inv(R_SS) @ R_ST)
    
    Special case |T|=0: last term is 0 (empty CDF = 1).
    Special case |S|=0: returns log Phi_d(z; R) where z = Phi^{-1}(1-p) for each i.
    
    Args:
        z: Array of shape (d,) with z_i = Phi^{-1}(u_i).
        active: Boolean mask of shape (d,) indicating active coordinates.
        R: Correlation matrix of shape (d, d).
        
    Returns:
        Log mixed partial value (scalar).
    """
    d = len(z)
    inactive = ~active
    idx_S = np.where(active)[0]
    idx_T = np.where(inactive)[0]
    s = len(idx_S)
    t = len(idx_T)
    
    if s == 0:
        # All inactive: return log Phi_d(z; R)
        if d == 1:
            return float(stats.norm.logcdf(z[0]))
        return float(np.log(np.maximum(
            multivariate_normal.cdf(z, mean=np.zeros(d), cov=R),
            1e-300
        )))
    
    z_S = z[idx_S]   # active z values
    R_SS = R[np.ix_(idx_S, idx_S)]
    
    # Term 1: log phi_|S|(z_S; R_SS) - log phi_|S|(z_S; I_S)
    log_term1 = _mvn_logpdf_zero_mean(z_S, R_SS) - _mvn_logpdf_identity(z_S)
    
    if t == 0:
        # All active: no conditional CDF term
        return log_term1
    
    z_T = z[idx_T]
    R_TT = R[np.ix_(idx_T, idx_T)]
    R_TS = R[np.ix_(idx_T, idx_S)]
    R_ST = R_TS.T
    
    # Conditional mean and covariance
    R_SS_inv = np.linalg.inv(R_SS)
    z_T_cond = z_T - R_TS @ R_SS_inv @ z_S      # conditional mean shift
    R_TT_S = R_TT - R_TS @ R_SS_inv @ R_ST      # Schur complement
    
    # Ensure R_TT_S is PSD
    R_TT_S = 0.5 * (R_TT_S + R_TT_S.T)  # symmetrize
    
    # Term 2: log Phi_|T|(z_T_cond; R_TT_S)
    if t == 1:
        log_term2 = float(stats.norm.logcdf(z_T_cond[0] / np.sqrt(R_TT_S[0, 0])))
    else:
        cdf_val = multivariate_normal.cdf(
            z_T_cond, mean=np.zeros(t), cov=R_TT_S
        )
        log_term2 = float(np.log(np.maximum(cdf_val, 1e-300)))
    
    return log_term1 + log_term2

def correlation_matrix_from_params(rho_12: float, rho_13: float, rho_23: float) -> np.ndarray:
    """Build 3x3 correlation matrix from off-diagonal parameters.
    
    Args:
        rho_12, rho_13, rho_23: Pairwise correlations.
        
    Returns:
        3x3 correlation matrix.
    """
    R = np.array([
        [1.0, rho_12, rho_13],
        [rho_12, 1.0, rho_23],
        [rho_13, rho_23, 1.0]
    ])
    return R

def is_positive_definite(R: np.ndarray) -> bool:
    """Check if a matrix is positive definite.
    
    For 3x3 correlation matrix: requires
    1 + 2*rho12*rho13*rho23 - rho12^2 - rho13^2 - rho23^2 > 0
    and all |rho_ij| < 1.
    """
    try:
        eigvals = np.linalg.eigvalsh(R)
        return bool(np.all(eigvals > 0))
    except np.linalg.LinAlgError:
        return False

def bivariate_correlation_matrix(rho: float) -> np.ndarray:
    """Build 2x2 correlation matrix."""
    return np.array([[1.0, rho], [rho, 1.0]])
