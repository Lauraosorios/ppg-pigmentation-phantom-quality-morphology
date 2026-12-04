"""
haemodynamics.py -- aortic and finger-phantom inlet pressure per recording
and per heart-rate x target-flow state (S2 Table).

Pressure was logged by a separate instrument and is not time-aligned with the
PPG; only per-recording summaries are used.
  - systolic / diastolic: median over cardiac cycles of the cycle peak and the
    trough preceding it (peaks at least 60 / (1.2 x upper HR bound) s apart);
  - MAP: mean of the 0.5 Hz low-passed signal after edge cropping.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FS, HR_SEARCH_BOUNDS, HEART_RATES, TARGET_FLOWS, iter_recordings, recording_id   # noqa: E402
from ppgphantom.filtering import lowpass_filter, crop_edges                                       # noqa: E402

SITES = {"Aorta_Pressure": "aorta", "Finger_Pressure": "finger"}


def systolic_diastolic(signal: np.ndarray, hr: int, fs: int = FS) -> tuple[float, float]:
    min_distance = max(int(fs * 60 / (HR_SEARCH_BOUNDS[hr][1] * 1.2)), 1)
    peaks, _ = find_peaks(signal, distance=min_distance)
    if len(peaks) < 2:
        return np.nan, np.nan
    sys_v, dia_v = [], []
    for i in range(1, len(peaks)):
        seg = signal[peaks[i - 1]:peaks[i] + 1]
        dia_v.append(float(seg.min()))
        sys_v.append(float(signal[peaks[i]]))
    return float(np.median(sys_v)), float(np.median(dia_v))


def mean_pressure(signal: np.ndarray, fs: int = FS) -> float:
    return float(np.mean(crop_edges(lowpass_filter(signal, fs=fs), fs=fs)))


def pressure_by_recording(pressure_dir: str) -> pd.DataFrame:
    rows = []
    for skin, rep, hr, flow in iter_recordings():
        path = os.path.join(pressure_dir, recording_id(skin, rep, hr, flow) + ".csv")
        if not os.path.exists(path):
            continue
        p = pd.read_csv(path)
        row = {"skin": skin, "replicate": rep, "hr": hr, "co_lmin": flow}
        for col, site in SITES.items():
            raw = p[col].to_numpy()
            row[f"{site}_systolic"], row[f"{site}_diastolic"] = systolic_diastolic(raw, hr)
            row[f"{site}_map"] = mean_pressure(raw)
        rows.append(row)
    return pd.DataFrame(rows)


_S2_COLUMNS = [("aorta_systolic", "Aorta systolic (mmHg)"), ("aorta_diastolic", "Aorta diastolic (mmHg)"),
               ("aorta_map", "Aorta MAP (mmHg)"), ("finger_systolic", "Finger-phantom systolic (mmHg)"),
               ("finger_diastolic", "Finger-phantom diastolic (mmHg)"), ("finger_map", "Finger-phantom MAP (mmHg)")]


def s2_table(rec: pd.DataFrame) -> pd.DataFrame:
    """Mean ± SD over the recordings (3 skin tones x 3 replicates) of each state."""
    rows = []
    for flow in TARGET_FLOWS:
        for hr in HEART_RATES:
            g = rec[(rec.hr == hr) & (rec.co_lmin == flow)]
            row = {"Heart rate (bpm)": hr, "Pump target flow (L/min)": flow}
            for col, label in _S2_COLUMNS:
                v = g[col].dropna()
                row[label] = f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else f"{v.mean():.1f}"
            row["n"] = int(g["aorta_systolic"].notna().sum())
            rows.append(row)
    return pd.DataFrame(rows)
