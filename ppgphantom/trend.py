"""
trend.py -- ordered pigmentation trend (pale -> medium -> dark) for every
feature x channel combination (47 features x 5 channels = 235).

Data layout: the nine heart-rate x target-flow states are blocks; within each
block the three skin tones are the ordered treatments. Each cell is the median
of the three replicate recordings, after rounding every recording value to
ROUND_SIG significant figures (so that values differing only by floating-point
noise tie).

Per combination:
  - Page's L test for ordered alternatives: exact one-sided p-values from the
    permutation distribution of within-block ranks (tie-aware); two-sided
    p = min(1, 2 x min(one-sided)).
  - Benjamini-Hochberg q over all 235 two-sided p-values.
  - rho_bar: mean within-state Spearman correlation between tone order and
    value, with a 95% block-bootstrap CI (states resampled with replacement).
  - Kendall's tau-b between tone order and value, pooled over the 27 cells,
    with a 95% block-bootstrap CI. In a resample, pairs formed between two
    copies of the same drawn state are excluded, so within-state pairs are
    not over-weighted.
  - Median dark - pale difference over the nine states with a 95%
    block-bootstrap CI, and the number of states whose dark - pale sign
    matches the sign of rho_bar.
  - MDC95 = 1.96 x sqrt(2) x s_w, with s_w the pooled SD of the three
    replicate recordings over the 27 skin x state conditions.
  - Tier: robust = q < 0.05, |median dark - pale| > MDC95 and Page's L
    direction (sign of rho_bar) identical in each replicate analysed on its
    own; exploratory = q < 0.05 but not robust; not significant = q >= 0.05.
"""

import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (ROUND_SIG, N_BOOT, BOOT_SEED, ALPHA_Q, MDC_Z, REPLICATES, SKIN_TONES,   # noqa: E402
                    CHANNELS)

META_COLS = ["skin", "replicate", "hr", "co_lmin", "channel"]
KEY_COLS = ["feature", "mode", "wavelength"]
TIERS = ["robust", "exploratory", "not_significant"]
_TONE_ORDER = np.arange(1, len(SKIN_TONES) + 1, dtype=float)


# =============================================================================
# Data preparation
# =============================================================================

def round_sig(x: np.ndarray, sig: int = ROUND_SIG) -> np.ndarray:
    """Round to `sig` significant figures via decimal formatting, so values that
    round to the same decimal become identical floats."""
    x = np.asarray(x, dtype=float)
    flat = [float(f"{v:.{sig}g}") if np.isfinite(v) else v for v in x.ravel()]
    return np.array(flat, dtype=float).reshape(x.shape)


def round_table(df: pd.DataFrame, sig: int = ROUND_SIG) -> pd.DataFrame:
    """Copy of a recording-level table with every non-metadata float column rounded."""
    out = df.copy()
    for c in out.columns:
        if c not in META_COLS and pd.api.types.is_float_dtype(out[c]):
            out[c] = round_sig(out[c].to_numpy(), sig)
    return out


def state_matrix(df: pd.DataFrame, feature: str, channel: str) -> pd.DataFrame:
    """Replicate median per (hr, co_lmin) state (rows) and skin tone (columns P, M, D)."""
    sub = df[df["channel"] == channel]
    med = sub.groupby(["skin", "hr", "co_lmin"])[feature].median().reset_index()
    piv = med.pivot(index=["hr", "co_lmin"], columns="skin", values=feature)
    for s in SKIN_TONES:
        if s not in piv.columns:
            piv[s] = np.nan
    return piv[SKIN_TONES].sort_index()


# =============================================================================
# Page's L test (exact, tie-aware)
# =============================================================================

def _within_block_ranks(Y: np.ndarray) -> np.ndarray:
    return rankdata(Y, method="average", axis=1)


def _page_null_pmf_doubled(ranks: np.ndarray) -> np.ndarray:
    """Exact null distribution of 2L: each block's observed rank vector is
    permuted over the k ordered treatments with equal probability,
    independently across blocks (average ranks are multiples of 0.5, so 2L is
    an integer)."""
    k = ranks.shape[1]
    j = np.arange(1, k + 1)
    perms = np.array(list(itertools.permutations(range(k))))
    pmf = np.array([1.0])
    for r in ranks:
        vals = (np.rint(2.0 * r).astype(int)[perms] * j).sum(axis=1)
        pmf = np.convolve(pmf, np.bincount(vals, minlength=vals.max() + 1) / len(perms))
    return pmf


def page_l_test(Y: np.ndarray) -> dict:
    """Page's L for an (n_blocks, k) matrix with columns in hypothesised order."""
    Y = np.asarray(Y, dtype=float)
    n, k = Y.shape
    ranks = _within_block_ranks(Y)
    L2 = int(np.rint(2.0 * (ranks * np.arange(1, k + 1)).sum()))
    pmf = _page_null_pmf_doubled(ranks)
    p_inc = float(min(1.0, pmf[L2:].sum()))
    p_dec = float(min(1.0, pmf[:L2 + 1].sum()))
    return {"page_L": L2 / 2.0, "page_p_increasing": p_inc, "page_p_decreasing": p_dec,
            "page_p_two_sided": float(min(1.0, 2.0 * min(p_inc, p_dec)))}


# =============================================================================
# Effect sizes and bootstrap
# =============================================================================

def block_spearman(Y: np.ndarray) -> np.ndarray:
    """Per-block Spearman correlation between tone order and value (Pearson
    correlation of tone order with within-block average ranks); 0 for a block
    whose values are all equal."""
    ranks = _within_block_ranks(np.asarray(Y, dtype=float))
    t = _TONE_ORDER - _TONE_ORDER.mean()
    rc = ranks - ranks.mean(axis=1, keepdims=True)
    denom = np.sqrt((t ** 2).sum() * (rc ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (rc * t).sum(axis=1) / denom
    return np.where(denom > 0, rho, 0.0)


def kendall_tau_b(Y: np.ndarray) -> float:
    """Kendall's tau-b between tone order (1, 2, 3) and value over all cells."""
    Y = np.asarray(Y, dtype=float)
    return float(kendalltau(np.tile(_TONE_ORDER, Y.shape[0]), Y.ravel(), variant="b")[0])


def bootstrap_indices(n_blocks: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """(n_boot, n_blocks) block indices drawn with replacement; shared by every combination."""
    return np.random.default_rng(seed).integers(0, n_blocks, size=(n_boot, n_blocks))


def percentile_ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(np.asarray(samples, float), [2.5, 97.5])
    return float(lo), float(hi)


def _block_counts(idx: np.ndarray, n_blocks: int) -> np.ndarray:
    out = np.zeros((idx.shape[0], n_blocks), dtype=float)
    np.add.at(out, (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel()), 1.0)
    return out


def _weighted_pair_sum(P_block: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Sum over pairs of distinct original observations of w * P, with w = m_s m_t
    between different blocks and w = m_s within a block (pairs between two
    copies of the same drawn block excluded)."""
    full = np.einsum("bs,st,bt->b", m, P_block, m)
    diag = np.diag(P_block)
    return full - (m ** 2) @ diag + m @ diag


def tau_b_bootstrap(Y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Pooled tau-b for every block-bootstrap resample in idx (B, n_blocks)."""
    Y = np.asarray(Y, dtype=float)
    n, k = Y.shape
    N = n * k
    x = np.tile(np.arange(1, k + 1), n).astype(float)
    y = Y.ravel()
    blk = np.repeat(np.arange(n), k)
    sx = np.sign(x[:, None] - x[None, :])
    sy = np.sign(y[:, None] - y[None, :])
    offdiag = ~np.eye(N, dtype=bool)

    def to_block(P):
        P = np.where(offdiag, P, 0.0)
        out = np.zeros((n, n))
        np.add.at(out, (blk[:, None].repeat(N, 1), blk[None, :].repeat(N, 0)), P)
        return out

    m = _block_counts(idx, n)
    S = _weighted_pair_sum(to_block(sx * sy), m) / 2.0
    n0 = _weighted_pair_sum(to_block(np.ones((N, N))), m) / 2.0
    n1 = _weighted_pair_sum(to_block((sx == 0).astype(float)), m) / 2.0
    n2 = _weighted_pair_sum(to_block((sy == 0).astype(float)), m) / 2.0
    denom = np.sqrt((n0 - n1) * (n0 - n2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, S / denom, np.nan)


# =============================================================================
# One feature x channel
# =============================================================================

def analyse_combination(Y: np.ndarray, idx: np.ndarray) -> dict:
    """All statistics for one (9 states x 3 tones) matrix."""
    Y = np.asarray(Y, dtype=float)
    res = page_l_test(Y)

    rho_blocks = block_spearman(Y)
    rho_bar = float(rho_blocks.mean())
    res["rho_bar"] = rho_bar
    res["rho_bar_ci_low"], res["rho_bar_ci_high"] = percentile_ci(rho_blocks[idx].mean(axis=1))

    res["kendall_tau_b"] = kendall_tau_b(Y)
    res["tau_b_ci_low"], res["tau_b_ci_high"] = percentile_ci(tau_b_bootstrap(Y, idx))

    pale, medium, dark = Y[:, 0], Y[:, 1], Y[:, 2]
    diff = dark - pale
    res["median_pale"] = float(np.median(pale))
    res["median_medium"] = float(np.median(medium))
    res["median_dark"] = float(np.median(dark))
    res["median_dark_minus_pale"] = float(np.median(diff))
    res["dmp_ci_low"], res["dmp_ci_high"] = percentile_ci(np.median(diff[idx], axis=1))

    sgn = np.sign(rho_bar)
    res["direction"] = "increasing" if sgn > 0 else "decreasing" if sgn < 0 else "flat"
    res["n_states_sign_match_rho"] = int((np.sign(diff) == sgn).sum()) if sgn != 0 else np.nan
    res["haemo_range_pale"] = float(pale.max() - pale.min())
    return res


def replicate_agreement(df: pd.DataFrame, feature: str, channel: str, overall_sign: float) -> bool:
    """True if the sign of rho_bar is the same nonzero sign in each replicate
    analysed on its own and equals the sign of the replicate-median analysis."""
    signs = []
    for rep in REPLICATES:
        Y = state_matrix(df[df["replicate"] == rep], feature, channel).dropna().to_numpy(float)
        signs.append(np.sign(block_spearman(Y).mean()))
    return bool(signs[0] != 0 and all(s == signs[0] for s in signs) and signs[0] == overall_sign)


def measurement_error(df: pd.DataFrame, feature: str, channel: str) -> dict:
    """Pooled within-condition SD of the 3 replicates over the 27 skin x state
    conditions, and MDC95."""
    g = df[df["channel"] == channel].groupby(["skin", "hr", "co_lmin"])[feature]
    counts = g.count()
    if len(counts) != 27 or (counts != 3).any():
        raise ValueError(f"{feature} / {channel}: expected 27 conditions x 3 replicates")
    s_w = float(np.sqrt(g.var(ddof=1).mean()))
    return {"s_w": s_w, "mdc95": MDC_Z * np.sqrt(2.0) * s_w}


# =============================================================================
# All 235 combinations
# =============================================================================

def run_trend_analysis(features: pd.DataFrame, morph_df: pd.DataFrame, sqi_df: pd.DataFrame) -> pd.DataFrame:
    """One row per feature x channel, with q values and tiers.

    features: feature, feature_family, source_table ("morphology" or "sqi").
    morph_df / sqi_df: recording-level tables (one row per recording x channel)."""
    tables = {"morphology": round_table(morph_df), "sqi": round_table(sqi_df)}
    idx = bootstrap_indices(9)
    rows = []
    for fr in features.itertuples(index=False):
        df = tables[fr.source_table]
        for channel in CHANNELS:
            Y = state_matrix(df, fr.feature, channel).dropna().to_numpy(float)
            res = analyse_combination(Y, idx)
            mode, wavelength = channel.split(" ", 1)
            rows.append({"feature": fr.feature, "feature_family": fr.feature_family, "mode": mode,
                         "wavelength": wavelength, "channel": channel, **res,
                         "replicates_agree": replicate_agreement(df, fr.feature, channel, np.sign(res["rho_bar"])),
                         **measurement_error(df, fr.feature, channel)})
    out = pd.DataFrame(rows)
    out["page_q_fdr_bh"] = multipletests(out["page_p_two_sided"], method="fdr_bh")[1]
    return assign_tiers(out)


def assign_tiers(res: pd.DataFrame) -> pd.DataFrame:
    d, mdc = res["median_dark_minus_pale"], res["mdc95"]
    with np.errstate(invalid="ignore", divide="ignore"):
        res["delta_over_mdc"] = d / mdc
        res["delta_over_haemo_range"] = d.abs() / res["haemo_range_pale"]
    res["above_mdc"] = d.abs() > mdc
    sig = res["page_q_fdr_bh"] < ALPHA_Q
    robust = sig & res["above_mdc"] & res["replicates_agree"]
    res["tier"] = np.where(robust, "robust", np.where(sig, "exploratory", "not_significant"))

    def reason(r: pd.Series) -> str:
        if r["tier"] != "exploratory":
            return ""
        out = []
        if not r["above_mdc"]:
            out.append("a")
        if not r["replicates_agree"]:
            out.append("b")
        return ", ".join(out)
    res["reason_not_robust"] = res.apply(reason, axis=1)
    return res
