"""Probabilistic forecast verification metrics & Diebold-Mariano HAC significance test.

Implements all scoring rules from Section 4.5 & Section 5:
- Brier Score (BS) and Brier Skill Score (BSS)
- Closed-form Gaussian Mixture Model CRPS (Grimit et al. 2006 / Gneiting & Raftery 2007)
- CRPS Skill Score (CRPSS)
- 95% Prediction Interval Coverage & Sharpness Width
- Area Under ROC Curve (AUC-ROC)
- Expected Calibration Error (ECE) & Reliability Diagram bins
- Two-sided Diebold-Mariano (DM) test with Newey-West HAC variance estimator
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import math
import numpy as np
from scipy.stats import norm


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def brier_skill_score(bs_model: float, bs_ref: float) -> float:
    if bs_ref <= 1e-12:
        return 0.0
    return float(1.0 - bs_model / bs_ref)


def _crps_aux_A(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Auxiliary function A(mu, sigma^2) = 2*sigma*phi(mu/sigma) + mu*(2*Phi(mu/sigma) - 1)."""
    sigma = np.sqrt(np.maximum(var, 1e-10))
    z = mu / sigma
    return 2.0 * sigma * norm.pdf(z) + mu * (2.0 * norm.cdf(z) - 1.0)


def gmm_crps(
    y_true: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Closed-form CRPS for a Gaussian Mixture Model (Eq. 21-22, Grimit et al. 2006).

    Args:
      y_true:  shape (N,)
      weights: shape (N, M), sum to 1 along axis=-1
      means:   shape (N, M)
      stds:    shape (N, M)
    Returns:
      crps per sample, shape (N,)
    """
    y = np.asarray(y_true, dtype=float)[:, None]  # (N, 1)
    w = np.asarray(weights, dtype=float)
    m = np.asarray(means, dtype=float)
    s = np.maximum(np.asarray(stds, dtype=float), 1e-4)
    v = s ** 2

    # First sum: sum_k pi_k A(y - mu_k, sigma_k^2)
    term1 = np.sum(w * _crps_aux_A(y - m, v), axis=-1)

    # Pairwise sum: 0.5 * sum_{k,l} pi_k pi_l A(mu_k - mu_l, sigma_k^2 + sigma_l^2)
    diff_m = m[:, :, None] - m[:, None, :]
    sum_v = v[:, :, None] + v[:, None, :]
    w_pair = w[:, :, None] * w[:, None, :]
    term2 = 0.5 * np.sum(w_pair * _crps_aux_A(diff_m, sum_v), axis=(-1, -2))

    return np.maximum(0.0, term1 - term2)


def gmm_pdf(x_grid: np.ndarray, weights: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Evaluate 1D truncated [0, 24] GMM probability density on x_grid."""
    w = np.asarray(weights, dtype=float)
    m = np.asarray(means, dtype=float)
    s = np.maximum(np.asarray(stds, dtype=float), 1e-4)

    raw = np.zeros_like(x_grid, dtype=float)
    norm_mass = 0.0
    for wk, mk, sk in zip(w, m, s):
        raw += wk * norm.pdf(x_grid, loc=mk, scale=sk)
        norm_mass += wk * (norm.cdf((24.0 - mk) / sk) - norm.cdf((0.0 - mk) / sk))
    return raw / max(norm_mass, 1e-8)


def gmm_quantiles(
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    qs: Tuple[float, ...] = (0.025, 0.5, 0.975),
) -> List[float]:
    """Compute quantiles of the truncated [0, 24] GMM via dense CDF inversion."""
    grid = np.linspace(0.0, 24.0, 481)
    pdf = gmm_pdf(grid, weights, means, stds)
    cdf = np.cumsum(pdf) * (grid[1] - grid[0])
    cdf = cdf / max(cdf[-1], 1e-9)
    return [round(float(np.interp(q, cdf, grid)), 3) for q in qs]


def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUC-ROC via rank statistic (Mann-Whitney U)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # Handle ties with average rank
    s_sorted = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
        i = j
    u_stat = np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def expected_calibration_error(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, List[dict]]:
    """Compute ECE and reliability diagram bin statistics."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece = 0.0
    bins_out: List[dict] = []

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            conf = float(np.mean(p[mask]))
            acc = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(acc - conf)
            bins_out.append({
                "bin_center": round(0.5 * (lo + hi), 3),
                "mean_pred": round(conf, 4),
                "obs_freq": round(acc, 4),
                "count": cnt,
            })
        else:
            bins_out.append({
                "bin_center": round(0.5 * (lo + hi), 3),
                "mean_pred": None,
                "obs_freq": None,
                "count": 0,
            })
    return float(ece), bins_out


def diebold_mariano_test(
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    lag: int | None = None,
) -> Dict[str, float]:
    """Two-sided Diebold-Mariano (1995) test with Newey-West (1987) HAC variance.

    Loss differential d_t = L(model) - L(baseline). Negative DM statistic favors model.
    Truncation lag defaults to h = floor(4 * (T / 100)^(2/9)) as specified in Sec. 5.
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_baseline, dtype=float)
    T = len(d)
    if T < 5:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_diff": 0.0, "lag": 0, "significant_95": False}

    d_bar = float(np.mean(d))
    d_c = d - d_bar
    h = int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0)))) if lag is None else int(lag)
    h = max(0, min(h, T - 2))

    # Newey-West Bartlett kernel HAC long-run variance
    gamma0 = float(np.dot(d_c, d_c) / T)
    lrv = gamma0
    for k in range(1, h + 1):
        w_k = 1.0 - k / (h + 1.0)
        gamma_k = float(np.dot(d_c[k:], d_c[:-k]) / T)
        lrv += 2.0 * w_k * gamma_k

    var_dbar = max(lrv / T, 1e-12)
    dm_stat = d_bar / math.sqrt(var_dbar)
    p_value = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))

    return {
        "dm_stat": round(dm_stat, 4),
        "p_value": round(p_value, 6),
        "mean_diff": round(d_bar, 6),
        "hac_se": round(math.sqrt(var_dbar), 6),
        "lag": h,
        "significant_95": bool(p_value < 0.05),
    }
