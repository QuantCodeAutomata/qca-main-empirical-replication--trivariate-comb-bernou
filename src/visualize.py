"""
Visualization module for Comb-Bernoulli / Gaussian copula results.

Produces:
  fig1 – Daily claim time series
  fig2 – Marginal lognormal QQ plots (3 subplots)
  fig3 – Bootstrap CI forest plot for rho parameters (exp1)
  fig4 – Bivariate vs trivariate rho comparison (exp4)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from typing import List, Optional, Dict

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def save_fig(fig: plt.Figure, name: str) -> str:
    """Save figure to results/ and return the path."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── Figure 1: daily claim time series ────────────────────────────────────────

def plot_daily_claims(panel: pd.DataFrame) -> str:
    """Plot daily aggregated claim amounts for Building, Contents, Profits."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    cols = ["Building", "Contents", "Profits"]
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for ax, col, c in zip(axes, cols, colours):
        y = panel[col].values
        pos_mask = y > 0
        ax.plot(panel.index, y, color=c, linewidth=0.4, alpha=0.6)
        ax.scatter(panel.index[pos_mask], y[pos_mask], color=c, s=1.5, alpha=0.5)
        ax.set_ylabel(col, fontsize=9)
        ax.set_yscale("symlog", linthresh=0.01)
        n_pos = int(pos_mask.sum())
        ax.set_title(f"{col}  (n_positive={n_pos})", fontsize=9)

    axes[-1].set_xlabel("Date")
    fig.suptitle("Danish Fire Insurance — Daily Claim Totals (1980–1990)\n"
                 "millions DKK, symlog scale", fontsize=11)
    fig.tight_layout()
    return save_fig(fig, "fig1_daily_claims.png")


# ── Figure 2: lognormal QQ plots ─────────────────────────────────────────────

def plot_marginal_qq(
    panel: pd.DataFrame,
    marginal_params,
) -> str:
    """QQ plots of positive log-claims against fitted lognormal."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    cols = ["Building", "Contents", "Profits"]

    for ax, col, mp in zip(axes, cols, marginal_params):
        x_pos = panel[col].values[panel[col].values > 0]
        log_x = np.log(x_pos)
        n = len(log_x)

        # Theoretical quantiles from fitted lognormal
        probs = (np.arange(1, n + 1) - 0.375) / (n + 0.25)  # Blom plotting positions
        q_theory = mp.mu + mp.sigma * stats.norm.ppf(probs)
        q_empirical = np.sort(log_x)

        ax.scatter(q_theory, q_empirical, s=4, alpha=0.5, color="#1f77b4")
        q_min, q_max = q_theory[0], q_theory[-1]
        ax.plot([q_min, q_max], [q_min, q_max], "r--", linewidth=1.2, label="45° line")
        ax.set_title(f"{col}\nμ={mp.mu:.3f}, σ={mp.sigma:.3f}, p={mp.p:.3f}", fontsize=9)
        ax.set_xlabel("Theoretical quantile", fontsize=8)
        ax.set_ylabel("Empirical quantile", fontsize=8)
        ax.legend(fontsize=7)

    fig.suptitle("Lognormal QQ Plots — Positive Claim Severities", fontsize=11)
    fig.tight_layout()
    return save_fig(fig, "fig2_marginal_qq.png")


# ── Figure 3: bootstrap CI forest plot ───────────────────────────────────────

def plot_bootstrap_ci(
    rho_est: Dict[str, float],
    boot_results: Dict,
    target: Dict[str, float],
) -> str:
    """Forest plot showing point estimates, 95% CIs, and paper target values."""
    params = [
        ("rho_12", "ρ₁₂  Building–Contents"),
        ("rho_13", "ρ₁₃  Building–Profits"),
        ("rho_23", "ρ₂₃  Contents–Profits"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))

    y_positions = [3, 2, 1]
    for ypos, (key, label) in zip(y_positions, params):
        est = rho_est[key]
        ci = boot_results[f"ci_{key}"]
        tgt = target.get(key, None)

        # CI line
        ax.hlines(ypos, ci[0], ci[1], colors="#1f77b4", linewidth=3, alpha=0.6)
        # Point estimate
        ax.scatter([est], [ypos], color="#1f77b4", s=60, zorder=5, label="Estimate" if ypos == 3 else "")
        # Paper target
        if tgt is not None:
            ax.scatter([tgt], [ypos], color="red", marker="x", s=60, zorder=6,
                       label="Paper target" if ypos == 3 else "")
        ax.text(ci[0] - 0.005, ypos, f"{ci[0]:.3f}", va="center", ha="right", fontsize=8)
        ax.text(ci[1] + 0.005, ypos, f"{ci[1]:.3f}", va="center", ha="left", fontsize=8)
        ax.text(0.0, ypos, label, va="center", ha="left", fontsize=9, transform=ax.get_yaxis_transform())

    ax.set_yticks([])
    ax.set_xlabel("Correlation ρ", fontsize=10)
    ax.set_xlim(0.5, 1.0)
    ax.set_title("Trivariate Gaussian Copula — Point Estimates and 95% Bootstrap CIs", fontsize=11)
    ax.legend(fontsize=8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.7)
    fig.tight_layout()
    return save_fig(fig, "fig3_bootstrap_ci.png")


# ── Figure 4: bivariate vs trivariate rho comparison ─────────────────────────

def plot_bivariate_vs_trivariate(
    exp4_results: Dict,
    exp1_copula: Dict,
) -> str:
    """Bar/dot comparison of bivariate and trivariate copula estimates."""
    pairs = [
        ("BC", "Building–Contents", "rho_12"),
        ("BP", "Building–Profits", "rho_13"),
        ("CP", "Contents–Profits", "rho_23"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(pairs))
    width = 0.35

    biv_vals, biv_lo, biv_hi = [], [], []
    tri_vals = []
    for pk, _, tri_key in pairs:
        r = exp4_results["pairs"][pk]
        biv_vals.append(r["rho"])
        biv_lo.append(r["rho"] - r["ci_rho"][0])
        biv_hi.append(r["ci_rho"][1] - r["rho"])
        tri_vals.append(exp1_copula.get(tri_key, float("nan")))

    biv_err = np.array([biv_lo, biv_hi])
    bars = ax.bar(x - width / 2, biv_vals, width, label="Bivariate fit",
                  color="#1f77b4", alpha=0.75)
    ax.errorbar(x - width / 2, biv_vals, yerr=biv_err,
                fmt="none", color="black", capsize=4, linewidth=1.2)
    ax.bar(x + width / 2, tri_vals, width, label="Trivariate fit",
           color="#ff7f0e", alpha=0.75)

    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in pairs], fontsize=9)
    ax.set_ylabel("Correlation ρ", fontsize=10)
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=9)
    ax.set_title("Table 8: Bivariate vs Trivariate Gaussian Copula Estimates\n"
                 "(error bars = 95% bootstrap CI)", fontsize=11)
    fig.tight_layout()
    return save_fig(fig, "fig4_bivariate_vs_trivariate.png")
