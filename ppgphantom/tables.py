"""
tables.py -- article tables built from the trend analysis (trend.py):

  Table 3  robust combinations
  S5 Table dark - pale difference per haemodynamic state, robust combinations
  S6 Table all 235 combinations
  S7 Table exploratory combinations and the reflectance-green non-ordered features

Numbers are rounded to 3 significant figures.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CHANNELS, HEART_RATES, TARGET_FLOWS   # noqa: E402
from ppgphantom.trend import round_table, state_matrix   # noqa: E402

FAMILY_ORDER = ["SQI", "Amplitude/area", "Composite index", "Width/duration", "Timing"]
# Reflectance-green features with a large dark - pale difference but no graded
# pale -> medium -> dark order (shown in Fig 11 and S7 Table)
GREEN_NONORDERED_FEATURES = ["AI", "Ap2/Ap1", "Au/Asp", "AC/DC"]
TIER_LABEL = {"robust": "robust", "exploratory": "exploratory", "not_significant": "not significant"}
REASON_LEGEND = ("Reason codes: a = |Δ| ≤ MDC95; b = replicates disagree; "
                 "c = medium ≈ or beyond dark (not graded).")


def s3f(x) -> float:
    """3 significant figures."""
    return np.nan if pd.isna(x) else float(f"{float(x):.3g}")


def s3f_text(x) -> str:
    """3 significant figures as text, positional notation."""
    return "" if pd.isna(x) else np.format_float_positional(s3f(x), trim="-")


def ci_text(est, lo, hi) -> str:
    return f"{s3f(est):.3g} [{s3f(lo):.3g}, {s3f(hi):.3g}]"


def ci_text_positional(text: str) -> str:
    import re
    return re.sub(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", lambda m: s3f_text(m.group(0)), text)


def rho_text(rho: float) -> str:
    """'9/9 ordered' when every state is strictly ordered (|rho_bar| = 1)."""
    return "9/9 ordered" if np.isclose(abs(rho), 1.0) else f"{s3f(rho):.3g}"


def sort_rows(df: pd.DataFrame, by_effect: bool = False) -> pd.DataFrame:
    """Family order, then |delta/MDC95| descending (by_effect) or feature name,
    then channel order."""
    d = df.assign(_fam=df["feature_family"].map(FAMILY_ORDER.index), _ch=df["channel"].map(CHANNELS.index),
                  _eff=-df["delta_over_mdc"].abs())
    keys = ["_fam", "_eff", "_ch"] if by_effect else ["_fam", "feature", "_ch"]
    return d.sort_values(keys, kind="mergesort").drop(columns=["_fam", "_ch", "_eff"]).reset_index(drop=True)


def _main_columns(df: pd.DataFrame) -> dict:
    return {
        "Family": df["feature_family"], "Mode": df["mode"], "Wavelength": df["wavelength"],
        "Feature": df["feature"],
        "Pale": df["median_pale"].map(s3f), "Medium": df["median_medium"].map(s3f),
        "Dark": df["median_dark"].map(s3f),
        "Δ [95% CI]": [ci_text(r.median_dark_minus_pale, r.dmp_ci_low, r.dmp_ci_high) for r in df.itertuples()],
    }


def table3(res: pd.DataFrame) -> pd.DataFrame:
    d = sort_rows(res[res["tier"] == "robust"], by_effect=True)
    t = pd.DataFrame(_main_columns(d))
    t["Δ/MDC95"] = d["delta_over_mdc"].map(s3f)
    t["ρ̄"] = d["rho_bar"].map(rho_text)
    t["q"] = d["page_q_fdr_bh"].map(s3f)
    t["State agreement (of 9)"] = d["n_states_sign_match_rho"].astype("Int64")
    t["Δ/haemodynamic range"] = d["delta_over_haemo_range"].map(s3f)
    return t


def s5_table(res: pd.DataFrame, morph_df: pd.DataFrame, sqi_df: pd.DataFrame,
             features: pd.DataFrame) -> pd.DataFrame:
    """Dark - pale per state for the robust combinations (Table 3 row order)."""
    d = sort_rows(res[res["tier"] == "robust"], by_effect=True)
    src = features.set_index("feature")["source_table"]
    tables = {"morphology": round_table(morph_df), "sqi": round_table(sqi_df)}
    rows = []
    for r in d.itertuples():
        piv = state_matrix(tables[src[r.feature]], r.feature, r.channel)
        diff = piv["D"] - piv["P"]
        rec = {"Family": r.feature_family, "Mode": r.mode, "Wavelength": r.wavelength, "Feature": r.feature}
        rec.update({f"{hr}bpm_{co}Lmin": s3f(diff.loc[(hr, co)]) for hr in HEART_RATES for co in TARGET_FLOWS})
        rec["Median Δ"] = s3f(r.median_dark_minus_pale)
        rows.append(rec)
    return pd.DataFrame(rows)


def s6_table(res: pd.DataFrame) -> pd.DataFrame:
    d = sort_rows(res)
    t = pd.DataFrame(_main_columns(d))
    t["MDC95"] = d["mdc95"].map(s3f)
    t["Δ/MDC95"] = d["delta_over_mdc"].map(s3f)
    t["ρ̄ [95% CI]"] = [ci_text(r.rho_bar, r.rho_bar_ci_low, r.rho_bar_ci_high) for r in d.itertuples()]
    t["τ-b [95% CI]"] = [ci_text(r.kendall_tau_b, r.tau_b_ci_low, r.tau_b_ci_high) for r in d.itertuples()]
    t["p"] = d["page_p_two_sided"].map(s3f)
    t["q"] = d["page_q_fdr_bh"].map(s3f)
    t["State agreement (of 9)"] = d["n_states_sign_match_rho"].astype("Int64")
    t["Δ/haemodynamic range"] = d["delta_over_haemo_range"].map(s3f)
    t["Tier"] = d["tier"].map(TIER_LABEL)
    return t


def s7_table(res: pd.DataFrame) -> pd.DataFrame:
    """Exploratory combinations and the reflectance-green non-ordered features,
    grouped by section and family (header rows have only the first cell set)."""
    abbr = {"Reflectance": "Refl.", "Transmittance": "Trans."}
    green = res["feature"].isin(GREEN_NONORDERED_FEATURES) & (res["channel"] == "Reflectance GREEN")
    sections = [("Exploratory", res[res["tier"] == "exploratory"], None),
                ("Non-ordered", res[green & (res["tier"] != "exploratory")], "c")]
    cols = ["Channel", "Feature", "Pale", "Medium", "Dark", "Δ [95% CI]", "Δ/MDC95", "ρ̄", "q",
            "State agreement (of 9)", "Reason"]
    rows = []
    for title, sec, code in sections:
        if sec.empty:
            continue
        rows.append({"Channel": title})
        sec = sort_rows(sec)
        for fam in FAMILY_ORDER:
            g = sec[sec["feature_family"] == fam]
            if g.empty:
                continue
            rows.append({"Channel": fam})
            for r in g.itertuples():
                q = s3f(r.page_q_fdr_bh)
                rows.append({
                    "Channel": f"{abbr[r.mode]} {r.wavelength if r.wavelength == 'IR' else r.wavelength.lower()}",
                    "Feature": r.feature, "Pale": s3f_text(r.median_pale), "Medium": s3f_text(r.median_medium),
                    "Dark": s3f_text(r.median_dark),
                    "Δ [95% CI]": ci_text_positional(ci_text(r.median_dark_minus_pale, r.dmp_ci_low,
                                                             r.dmp_ci_high)),
                    "Δ/MDC95": s3f_text(r.delta_over_mdc), "ρ̄": s3f_text(r.rho_bar),
                    "q": "< 0.001" if r.page_q_fdr_bh < 0.001 else s3f_text(q),
                    "State agreement (of 9)": "" if pd.isna(r.n_states_sign_match_rho)
                    else str(int(r.n_states_sign_match_rho)),
                    "Reason": code or r.reason_not_robust})
    rows += [{}, {"Channel": REASON_LEGEND}]
    return pd.DataFrame(rows, columns=cols).fillna("")


def write_xlsx(df: pd.DataFrame, path: str, sheet: str) -> None:
    df.to_excel(path, sheet_name=sheet, index=False)
