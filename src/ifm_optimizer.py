"""
IFM Stage 2: Gaussian copula correlation estimation via active-set likelihood.

Vectorised implementation: observations are grouped by their active-set pattern
(2^d distinct patterns for dimension d).  All matrix factorisations per pattern
are computed once, then numpy/scipy vectorised routines handle the full batch.

Parameterisation note: the optimiser works on theta = (theta1, theta2, theta3)
using the hyperspherical (Cholesky-angle) decomposition so that R is always PD
for all unconstrained theta.  The forward map is:
    rho_12 = sin(theta1)
    rho_13 = sin(theta2)
    rho_23 = sin(theta1)*sin(theta2) + cos(theta1)*cos(theta2)*sin(theta3)

# Custom — Context7 found no library equivalent for Comb-Bernoulli IFM Stage 2
"""
import numpy as np
from scipy import stats, optimize
from scipy.stats import multivariate_normal
from typing import Tuple, List, Optional
from src.marginals import MarginalParams, comb_bernoulli_cdf, lognormal_logpdf
from src.gaussian_copula import (
    correlation_matrix_from_params,
    bivariate_correlation_matrix,
    is_positive_definite,
)


# ── module-level GL quadrature nodes (pre-computed once) ─────────────────────
# 20-point GL for BVN (Genz 2004)
_GL20_NODES = np.array([
    -0.9931286, -0.9639719, -0.9122344, -0.8391170, -0.7463061,
    -0.6360537, -0.5108670, -0.3737061, -0.2277859, -0.0765265,
     0.0765265,  0.2277859,  0.3737061,  0.5108670,  0.6360537,
     0.7463061,  0.8391170,  0.9122344,  0.9639719,  0.9931286,
])
_GL20_WEIGHTS = np.array([
    0.01761401, 0.04060143, 0.06267205, 0.08327674, 0.10193012,
    0.11819453, 0.13168864, 0.14209581, 0.14917298, 0.15275339,
    0.15275339, 0.14917298, 0.14209581, 0.13168864, 0.11819453,
    0.10193012, 0.08327674, 0.06267205, 0.04060143, 0.01761401,
])
# 32-point GL for TVN outer integral
_GL32_NODES, _GL32_WEIGHTS = np.polynomial.legendre.leggauss(32)

# ── hyperspherical parameterisation helpers ───────────────────────────────────

def theta_to_rho(theta: np.ndarray) -> np.ndarray:
    """Map unconstrained angles theta ∈ ℝ³ → correlations (rho_12, rho_13, rho_23).

    Uses hyperspherical (Cholesky-angle) decomposition guaranteeing R is PD.
    The transform is based on the unit lower-triangular Cholesky factor L where:
        L_11 = 1
        L_21 = sin(θ₁),           L_22 = cos(θ₁)
        L_31 = sin(θ₂),           L_32 = cos(θ₂)·sin(θ₃),  L_33 = cos(θ₂)·cos(θ₃)
    and R = L L'.
    """
    t1, t2, t3 = theta
    rho_12 = np.sin(t1)
    rho_13 = np.sin(t2)
    rho_23 = np.sin(t1) * np.sin(t2) + np.cos(t1) * np.cos(t2) * np.sin(t3)
    return np.array([rho_12, rho_13, rho_23])


def rho_to_theta(rho: np.ndarray) -> np.ndarray:
    """Inverse map correlations → angles theta."""
    rho_12, rho_13, rho_23 = rho
    t1 = np.arcsin(np.clip(rho_12, -1 + 1e-9, 1 - 1e-9))
    t2 = np.arcsin(np.clip(rho_13, -1 + 1e-9, 1 - 1e-9))
    cos1, cos2 = np.cos(t1), np.cos(t2)
    if abs(cos1 * cos2) < 1e-9:
        t3 = 0.0
    else:
        sin3 = np.clip(
            (rho_23 - np.sin(t1) * np.sin(t2)) / (cos1 * cos2), -1 + 1e-9, 1 - 1e-9
        )
        t3 = np.arcsin(sin3)
    return np.array([t1, t2, t3])

# ── helpers ──────────────────────────────────────────────────────────────────

def compute_u_matrix(
    data: np.ndarray, marginal_params: List[MarginalParams]
) -> np.ndarray:
    """Transform raw observations to copula uniform scale U = F_i(x_i).

    Args:
        data: (n, d) raw claim amounts.
        marginal_params: List of d MarginalParams.

    Returns:
        (n, d) array with values clipped to (1e-10, 1-1e-10).
    """
    n, d = data.shape
    U = np.empty((n, d))
    for j, params in enumerate(marginal_params):
        U[:, j] = comb_bernoulli_cdf(data[:, j], params)
    return U


def _log_margin_matrix(
    data: np.ndarray, marginal_params: List[MarginalParams]
) -> np.ndarray:
    """Return (n, d) array of log(p_i * psi_i(x_i)) for positive entries, 0 elsewhere."""
    n, d = data.shape
    lm = np.zeros((n, d))
    for i, mp in enumerate(marginal_params):
        pos = data[:, i] > 0
        if pos.any():
            lm[pos, i] = np.log(mp.p) + lognormal_logpdf(data[pos, i], mp.mu, mp.sigma)
    return lm


# ── vectorised Gaussian copula mixed-partial log ──────────────────────────────

def _vec_mvn_logpdf_ratio(z_S: np.ndarray, R_SS: np.ndarray) -> np.ndarray:
    """Vectorised log phi_s(z_S; R_SS) - log phi_s(z_S; I_s) for a batch.

    Args:
        z_S: (n_pat, s) batch of z values for active coordinates.
        R_SS: (s, s) correlation sub-matrix.

    Returns:
        (n_pat,) array of log density-ratio values.
    """
    s = R_SS.shape[0]
    if s == 0:
        return np.zeros(z_S.shape[0])
    _, logdet = np.linalg.slogdet(R_SS)
    R_inv = np.linalg.inv(R_SS)
    quad_R = np.einsum('ni,ij,nj->n', z_S, R_inv, z_S)
    quad_I = np.einsum('ni,ni->n', z_S, z_S)
    return -0.5 * (logdet + quad_R - quad_I)


def _bvn_cdf_batch(h: np.ndarray, k: np.ndarray, rho: float) -> np.ndarray:
    """Vectorised bivariate normal CDF Φ_2(h, k; rho) via Genz (2004).

    Implements the Genz (2004) Gauss-Legendre algorithm which is fully
    vectorised over observations, runs in O(n × n_pts) time, and achieves
    machine-precision accuracy.  For |rho| ≤ 0.925 (our case):

        BVN = Φ(-h)·Φ(-k) + (asr/4π) Σ w_i exp((x_i·h·k - hs)/(1-x_i²))

    where asr = arcsin(rho), x_i = sin(asr·(1+xi)/2), and (xi, wi) are
    20-point Gauss-Legendre nodes/weights on [-1,1].

    Reference: Genz, A. (2004). Numerical computation of rectangular
    bivariate and trivariate normal and t probabilities. Statistics and
    Computing 14, 251-260.

    Args:
        h, k: (n,) arrays of upper integration limits (standardised).
        rho: scalar correlation in (-1, 1).

    Returns:
        (n,) array of BVN values, clipped to [1e-300, 1].
    """
    # Custom — Context7 found no library equivalent for vectorised BVN
    # Use module-level 20-point GL nodes (pre-computed once)
    _GL_NODES = _GL20_NODES
    _GL_WEIGHTS = _GL20_WEIGHTS
    h = np.asarray(h, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    rho = float(rho)
    scalar = h.ndim == 0
    h = np.atleast_1d(h)
    k = np.atleast_1d(k)

    # Genz (2004) computes the UPPER orthant P(X > dh, Y > dk).
    # Lower-tail CDF Φ₂(h,k;ρ) = P(X≤h,Y≤k) = upper_orthant(−h,−k;ρ).
    # Substituting dh=−h, dk=−k the base term Φ(−dh)Φ(−dk) = Φ(h)Φ(k),
    # and the correction integral is unchanged (hk = (−h)(−k) = hk, hs same).
    # Result: Φ₂(h,k;ρ) = Φ(h)Φ(k) + asr/(4π) Σ wᵢ exp[(xᵢhk−hs)/(1−xᵢ²)]
    if abs(rho) <= 0.925:
        hs = 0.5 * (h * h + k * k)      # (h²+k²)/2
        hk = h * k                        # h·k
        asr = np.arcsin(rho)
        # xᵢ = sin(asr·(1+ξᵢ)/2) for ξᵢ ∈ [-1,1]  →  xᵢ = sin(θᵢ), θᵢ ∈ [0,asr]
        xs = np.sin(asr * (_GL_NODES + 1.0) / 2.0)   # (n_pts,)
        # cos²(θᵢ) = 1 − sin²(θᵢ) = 1 − xᵢ²
        num = xs[:, None] * hk[None, :] - hs[None, :]  # (n_pts, n)
        denom = 1.0 - xs[:, None] ** 2                  # (n_pts, 1)
        integral = (_GL_WEIGHTS[:, None] * np.exp(num / denom)).sum(axis=0)  # (n,)
        bvn = stats.norm.cdf(h) * stats.norm.cdf(k) + asr * integral / (4.0 * np.pi)
    else:
        # High-correlation fallback.  For |rho| > 0.925 use the Drezner (1978)
        # limit-shifted formula: decompose into two arcsin integrals.
        # For ρ > 0.925:  Φ₂(h,k;ρ) ≈ Φ(min(h,k)) when ρ→1, so
        # bvn = Φ(h)Φ(k) + correction around the boundary.
        # Here we fall back to a small-ε correction via the arcsin identity.
        sign = np.sign(rho)
        hs = 0.5 * (h * h + k * k)
        hk = h * k
        bs = np.clip((1.0 - rho) * (1.0 + rho), 0.0, 1.0)   # 1 − ρ²
        asr_hc = np.arcsin(np.clip(1.0 - sign * np.sqrt(bs), -1.0, 1.0))
        xs = np.sin(asr_hc * (_GL_NODES + 1.0) / 2.0)
        num = xs[:, None] * hk[None, :] - hs[None, :]
        denom = 1.0 - xs[:, None] ** 2
        integral = (_GL_WEIGHTS[:, None] * np.exp(num / denom)).sum(axis=0)
        bvn_body = asr_hc * integral / (4.0 * np.pi)
        if rho > 0:
            bvn = bvn_body + stats.norm.cdf(np.minimum(h, k))
        else:
            bvn = bvn_body + np.maximum(
                stats.norm.cdf(h) - stats.norm.cdf(-k), 0.0
            )

    result = np.clip(bvn, 1e-300, 1.0)
    return float(result[0]) if scalar else result


def _vec_cond_cdf_log(
    z_S: np.ndarray,
    z_T: np.ndarray,
    R_SS: np.ndarray,
    R_TT: np.ndarray,
    R_TS: np.ndarray,
) -> np.ndarray:
    """Vectorised log Phi_t(z_T_cond; R_TT.S) for a batch.

    Args:
        z_S: (n_pat, s), z_T: (n_pat, t)  active/inactive z values.
        R_SS, R_TT, R_TS: sub-blocks of the correlation matrix.

    Returns:
        (n_pat,) array of log CDF values.
    """
    t = z_T.shape[1]
    R_SS_inv = np.linalg.inv(R_SS)
    R_ST = R_TS.T
    # Conditional mean offset: (n_pat, t)
    z_T_cond = z_T - (R_TS @ R_SS_inv @ z_S.T).T
    # Schur complement covariance
    R_TT_S = R_TT - R_TS @ R_SS_inv @ R_ST
    R_TT_S = 0.5 * (R_TT_S + R_TT_S.T)  # symmetrise

    if t == 1:
        var = float(R_TT_S[0, 0])
        return stats.norm.logcdf(z_T_cond[:, 0] / np.sqrt(var))

    if t == 2:
        # Use the exact bivariate normal CDF using the correlation factoring:
        # standardise both dimensions by the Schur-complement std dev
        sd0 = np.sqrt(max(float(R_TT_S[0, 0]), 1e-12))
        sd1 = np.sqrt(max(float(R_TT_S[1, 1]), 1e-12))
        rho_cond = float(R_TT_S[0, 1]) / (sd0 * sd1)
        rho_cond = float(np.clip(rho_cond, -0.9999, 0.9999))
        h_std = z_T_cond[:, 0] / sd0
        k_std = z_T_cond[:, 1] / sd1
        cdf_vals = _bvn_cdf_batch(h_std, k_std, rho_cond)
        return np.log(np.maximum(cdf_vals, 1e-300))

    # t >= 3: general multivariate normal CDF
    cdf_vals = multivariate_normal.cdf(z_T_cond, mean=np.zeros(t), cov=R_TT_S)
    return np.log(np.maximum(cdf_vals, 1e-300))


def _pattern_copula_log(
    z_batch: np.ndarray,
    idx_S: List[int],
    idx_T: List[int],
    R: np.ndarray,
    d: int,
) -> np.ndarray:
    """Compute log copula mixed-partial for a batch sharing the same active-set pattern.

    Args:
        z_batch: (n_pat, d) transformed observations.
        idx_S: list of active coordinate indices.
        idx_T: list of inactive coordinate indices.
        R: full (d, d) correlation matrix.
        d: dimension.

    Returns:
        (n_pat,) array of log copula contributions.
    """
    s, t = len(idx_S), len(idx_T)

    if s == 0:
        # All inactive: z values are the same for every observation.
        # Compute the full-dimensional CDF once and broadcast.
        z_const = z_batch[0]
        if d == 1:
            log_val = float(stats.norm.logcdf(z_const[0]))
        elif d == 2:
            log_val = float(np.log(max(
                _bvn_cdf_batch(z_const[[0]], z_const[[1]], float(R[0, 1]))[0],
                1e-300,
            )))
        elif d == 3:
            # Fast trivariate CDF via 1-D Gauss-Legendre + BVN.
            # Φ₃(h;R) = ∫₀^{Φ(h₁)} Φ₂(a(Φ⁻¹(u)), b(Φ⁻¹(u)); ρ̃₂₃) du
            # a(x)=(h₂−R₁₂x)/√(1−R₁₂²), b(x)=(h₃−R₁₃x)/√(1−R₁₃²)
            # ρ̃₂₃=(R₂₃−R₁₂R₁₃)/(√(1−R₁₂²)√(1−R₁₃²))
            h1, h2, h3 = z_const[0], z_const[1], z_const[2]
            r12, r13, r23 = float(R[0, 1]), float(R[0, 2]), float(R[1, 2])
            s12 = np.sqrt(max(1.0 - r12 ** 2, 1e-14))
            s13 = np.sqrt(max(1.0 - r13 ** 2, 1e-14))
            rho_c = np.clip((r23 - r12 * r13) / (s12 * s13), -0.9999, 0.9999)
            uh1 = float(stats.norm.cdf(h1))
            # GL nodes on [0, uh1] via u = uh1*(1+ξ)/2 — use pre-computed 32-pt nodes
            u_pts = uh1 * (_GL32_NODES + 1.0) / 2.0          # (N,)
            x_pts = stats.norm.ppf(np.clip(u_pts, 1e-14, 1 - 1e-14))
            a_pts = (h2 - r12 * x_pts) / s12
            b_pts = (h3 - r13 * x_pts) / s13
            bvn_vals = _bvn_cdf_batch(a_pts, b_pts, rho_c)   # (N,)
            cdf_val = float(np.dot(_GL32_WEIGHTS, bvn_vals) * uh1 / 2.0)
            log_val = np.log(max(cdf_val, 1e-300))
        else:
            cdf_val = float(multivariate_normal.cdf(z_const, mean=np.zeros(d), cov=R))
            log_val = np.log(max(cdf_val, 1e-300))
        return np.full(len(z_batch), log_val)

    z_S = z_batch[:, idx_S]
    R_SS = R[np.ix_(idx_S, idx_S)]
    term1 = _vec_mvn_logpdf_ratio(z_S, R_SS)

    if t == 0:
        return term1

    z_T = z_batch[:, idx_T]
    R_TT = R[np.ix_(idx_T, idx_T)]
    R_TS = R[np.ix_(idx_T, idx_S)]
    term2 = _vec_cond_cdf_log(z_S, z_T, R_SS, R_TT, R_TS)
    return term1 + term2


# ── public likelihood functions ───────────────────────────────────────────────

def copula_loglik_3d(
    rho_params: np.ndarray,
    data: np.ndarray,
    marginal_params: List[MarginalParams],
    U: Optional[np.ndarray] = None,
    log_margin_sum: Optional[np.ndarray] = None,
) -> float:
    """Vectorised trivariate Comb-Bernoulli active-set log-likelihood.

    Groups the 4018 observations by their 8 active-set pattern and processes
    each group with a single batch of numpy/scipy vectorised calls.

    Args:
        rho_params: [rho_12, rho_13, rho_23].
        data: (n, 3) raw claim amounts.
        marginal_params: List of 3 MarginalParams.
        U: Pre-computed (n, 3) uniform matrix (avoids recomputation during optimisation).
        log_margin_sum: Pre-computed (n,) sum of log-marginal terms per observation.

    Returns:
        Scalar total log-likelihood.
    """
    rho_12, rho_13, rho_23 = rho_params
    R = correlation_matrix_from_params(rho_12, rho_13, rho_23)
    if not is_positive_definite(R):
        return -1e15

    if U is None:
        U = compute_u_matrix(data, marginal_params)
    Z = np.clip(stats.norm.ppf(U), -8.0, 8.0)  # (n, 3)

    if log_margin_sum is None:
        log_margin_sum = _log_margin_matrix(data, marginal_params).sum(axis=1)

    # Encode active-set pattern as integer 0-7 (MSB = dim 0)
    active = data > 0  # (n, 3) bool
    pattern = active[:, 0].astype(np.int8) * 4 + active[:, 1].astype(np.int8) * 2 + active[:, 2].astype(np.int8)

    total_ll = 0.0
    for pat in range(8):
        idx = np.where(pattern == pat)[0]
        if idx.size == 0:
            continue
        s_bits = [(pat >> 2) & 1, (pat >> 1) & 1, pat & 1]
        idx_S = [i for i in range(3) if s_bits[i]]
        idx_T = [i for i in range(3) if not s_bits[i]]
        log_cop = _pattern_copula_log(Z[idx], idx_S, idx_T, R, d=3)
        total_ll += float(log_cop.sum()) + float(log_margin_sum[idx].sum())

    return total_ll


def copula_loglik_2d(
    rho: float,
    data: np.ndarray,
    marginal_params: List[MarginalParams],
    U: Optional[np.ndarray] = None,
    log_margin_sum: Optional[np.ndarray] = None,
) -> float:
    """Vectorised bivariate Comb-Bernoulli active-set log-likelihood.

    Args:
        rho: Scalar correlation in (-1, 1).
        data: (n, 2) raw claim amounts.
        marginal_params: List of 2 MarginalParams.
        U: Pre-computed (n, 2) uniform matrix.
        log_margin_sum: Pre-computed (n,) log-marginal sums.

    Returns:
        Scalar total log-likelihood.
    """
    if abs(rho) >= 0.9999:
        return -1e15
    R = bivariate_correlation_matrix(rho)
    if not is_positive_definite(R):
        return -1e15

    if U is None:
        U = compute_u_matrix(data, marginal_params)
    Z = np.clip(stats.norm.ppf(U), -8.0, 8.0)  # (n, 2)

    if log_margin_sum is None:
        log_margin_sum = _log_margin_matrix(data, marginal_params).sum(axis=1)

    active = data > 0
    pattern = active[:, 0].astype(np.int8) * 2 + active[:, 1].astype(np.int8)

    total_ll = 0.0
    for pat in range(4):
        idx = np.where(pattern == pat)[0]
        if idx.size == 0:
            continue
        s_bits = [(pat >> 1) & 1, pat & 1]
        idx_S = [i for i in range(2) if s_bits[i]]
        idx_T = [i for i in range(2) if not s_bits[i]]
        log_cop = _pattern_copula_log(Z[idx], idx_S, idx_T, R, d=2)
        total_ll += float(log_cop.sum()) + float(log_margin_sum[idx].sum())

    return total_ll


# ── optimisers ────────────────────────────────────────────────────────────────

def fit_trivariate_copula(
    data: np.ndarray,
    marginal_params: List[MarginalParams],
    rho_init: Optional[np.ndarray] = None,
    skip_grid: bool = False,
) -> Tuple[np.ndarray, float]:
    """IFM Stage 2: Estimate trivariate Gaussian copula correlations.

    Optimises over unconstrained angles (theta1, theta2, theta3) via the
    hyperspherical Cholesky-angle reparameterisation, guaranteeing R is always
    positive-definite.  The result is mapped back to (rho_12, rho_13, rho_23).

    Args:
        data: (n, 3) raw claim amounts.
        marginal_params: List of 3 MarginalParams.
        rho_init: Initial [rho_12, rho_13, rho_23] (optional; defaults to MLE warm-start).
        skip_grid: If True, skip the 216-point coarse grid and only refine from
                   rho_init and 2 fixed seeds (used in bootstrap for speed).

    Returns:
        (rho_estimates, log_likelihood) where rho_estimates = [rho_12, rho_13, rho_23].
    """
    if rho_init is None:
        rho_init = np.array([0.5, 0.5, 0.5])

    U = compute_u_matrix(data, marginal_params)
    lms = _log_margin_matrix(data, marginal_params).sum(axis=1)

    def neg_loglik_theta(theta: np.ndarray) -> float:
        """Negative log-likelihood in the unconstrained theta parameterisation."""
        rho = theta_to_rho(theta)
        return -copula_loglik_3d(rho, data, marginal_params, U=U, log_margin_sum=lms)

    best_grid_rho = None
    if not skip_grid:
        # Step 1: coarse grid search over rho to find a warm start.
        # Grid: rho_ij ∈ {0.1, 0.3, 0.5, 0.65, 0.75, 0.85} — avoids non-PD extremes.
        grid_vals = np.array([0.1, 0.3, 0.5, 0.65, 0.75, 0.85])
        best_grid_ll = -np.inf
        for r12 in grid_vals:
            for r13 in grid_vals:
                for r23 in grid_vals:
                    rho_cand = np.array([r12, r13, r23])
                    if is_positive_definite(correlation_matrix_from_params(*rho_cand)):
                        ll = copula_loglik_3d(rho_cand, data, marginal_params, U=U, log_margin_sum=lms)
                        if ll > best_grid_ll:
                            best_grid_ll = ll
                            best_grid_rho = rho_cand

    # Step 2: local refinement from warm start and several seeds.
    # In skip_grid mode use only rho_init + one fixed fallback (much faster for bootstrap).
    if skip_grid:
        rho_starts = [rho_init, np.array([0.75, 0.65, 0.78])]
    else:
        rho_starts = [
            rho_init,
            np.array([0.3, 0.3, 0.3]),
            np.array([0.7, 0.5, 0.6]),
            np.array([0.6, 0.7, 0.8]),
            np.array([0.75, 0.65, 0.78]),
        ]
    if best_grid_rho is not None:
        rho_starts.append(best_grid_rho)
    theta_starts = [rho_to_theta(r) for r in rho_starts]

    best_result = None
    best_ll = np.inf

    for theta0 in theta_starts:
        try:
            # eps=1e-4 avoids CDF numerical noise that dominates at smaller scales
            result = optimize.minimize(
                neg_loglik_theta, theta0,
                method='L-BFGS-B',
                options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-6, 'eps': 1e-4},
            )
            if result.fun < best_ll:
                best_ll = result.fun
                best_result = result
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError('Trivariate copula optimisation failed for all starting points')

    rho_hat = theta_to_rho(best_result.x)
    return rho_hat, -best_result.fun


def fit_bivariate_copula(
    data: np.ndarray,
    marginal_params: List[MarginalParams],
    rho_init: float = 0.5,
    skip_grid: bool = False,
) -> Tuple[float, float]:
    """IFM Stage 2: Estimate bivariate Gaussian copula correlation.

    Uses the tanh reparameterisation t → rho = tanh(t) so the optimiser works
    on an unconstrained scalar, avoiding line-search failures at the boundary.

    Args:
        data: (n, 2) raw claim amounts.
        marginal_params: List of 2 MarginalParams.
        rho_init: Initial correlation guess (rho domain).
        skip_grid: If True, use only rho_init as start (for bootstrap speed).

    Returns:
        (rho_estimate, log_likelihood).
    """
    U = compute_u_matrix(data, marginal_params)
    lms = _log_margin_matrix(data, marginal_params).sum(axis=1)

    def neg_loglik_t(t_arr: np.ndarray) -> float:
        rho = float(np.tanh(t_arr[0]))
        return -copula_loglik_2d(rho, data, marginal_params, U=U, log_margin_sum=lms)

    best_result = None
    best_ll = np.inf
    rho_starts = [rho_init] if skip_grid else [rho_init, 0.3, 0.5, 0.7, 0.0]
    for rho0 in rho_starts:
        t0 = np.arctanh(np.clip(rho0, -0.999, 0.999))
        try:
            result = optimize.minimize(
                neg_loglik_t, [t0],
                method='L-BFGS-B',
                options={'maxiter': 2000, 'ftol': 1e-12, 'gtol': 1e-6, 'eps': 1e-4},
            )
            if result.fun < best_ll:
                best_ll = result.fun
                best_result = result
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError('Bivariate copula optimisation failed')

    rho_hat = float(np.tanh(best_result.x[0]))
    return rho_hat, -best_result.fun
