"""
channel_quality.py -- per-recording signal level and harmonic content for all
six channels, including transmittance green (S4 Table, S2 Fig).

Spectrum: Welch PSD of the raw signal (edges cropped, linear detrend), 30 s
Hann segments with 50% overlap (0.033 Hz resolution). f0 = pump rate / 60.
  - noise floor: median PSD over 0.5-10 Hz, excluding +/-0.1 Hz around every
    harmonic k x f0 in that band;
  - highest harmonic: highest k x f0 (k = 1, 2, ... without a gap, up to 10 Hz)
    whose peak PSD within +/-0.1 Hz is >= 6 dB above the noise floor;
  - DC: mean raw level; AC rms: 0.5-8 Hz band-pass;
  - SNR: 10 log10(sum AC^2 / sum noise^2), noise = > 8 Hz high-pass (the SNR
    SQI definition, applied to the whole recording).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, filtfilt, welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (FS, EDGE_CROP_SECONDS, BP_LOW_HZ, BP_HIGH_HZ, HP_CUTOFF_HZ, FILTER_ORDER,   # noqa: E402
                    ALL_CHANNELS, SKIN_TONES, SKIN_LABELS, iter_recordings, recording_id)

SEGMENT_SECONDS = 30
BAND_HZ = (0.5, 10.0)
HARMONIC_HALF_WIDTH_HZ = 0.1
THRESHOLD_DB = 6.0
MAX_K = 10
# local floor around f0, used for the peak-to-floor annotation in S2 Fig
PEAK_HALF_WIDTH_HZ = 0.1
FLOOR_HALF_WIDTH_HZ = 0.5
FLOOR_EXCLUDE_HALF_WIDTH_HZ = 0.2

_B_BP, _A_BP = butter(FILTER_ORDER, [BP_LOW_HZ / (FS / 2), BP_HIGH_HZ / (FS / 2)], btype="band")
_B_HP, _A_HP = butter(FILTER_ORDER, HP_CUTOFF_HZ / (FS / 2), btype="high")


def welch_psd(raw: np.ndarray, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    crop = int(EDGE_CROP_SECONDS * fs)
    x = detrend(np.asarray(raw, dtype=float)[crop:-crop], type="linear")
    return welch(x, fs=fs, window="hann", nperseg=int(SEGMENT_SECONDS * fs),
                 noverlap=int(SEGMENT_SECONDS * fs) // 2)


def peak_to_floor_db(raw: np.ndarray, f0: float, fs: float = FS) -> float:
    """Peak PSD within f0 +/- 0.1 Hz over the median PSD within f0 +/- 0.5 Hz
    (excluding f0 +/- 0.2 Hz), in dB."""
    f, pxx = welch_psd(raw, fs)
    peak = float(pxx[np.abs(f - f0) <= PEAK_HALF_WIDTH_HZ].max())
    fl = (np.abs(f - f0) <= FLOOR_HALF_WIDTH_HZ) & (np.abs(f - f0) > FLOOR_EXCLUDE_HALF_WIDTH_HZ)
    floor = float(np.median(pxx[fl]))
    return 10.0 * np.log10(peak / floor) if floor > 0 else np.inf


def harmonic_metrics(raw: np.ndarray, f0: float, fs: float = FS) -> dict:
    crop = int(EDGE_CROP_SECONDS * fs)
    raw = np.asarray(raw, dtype=float)
    f, pxx = welch_psd(raw, fs)

    ks = [k for k in range(1, MAX_K + 1) if k * f0 <= BAND_HZ[1] + 1e-9]
    in_band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    near_h = np.zeros_like(f, dtype=bool)
    for k in ks:
        near_h |= np.abs(f - k * f0) <= HARMONIC_HALF_WIDTH_HZ
    floor = float(np.median(pxx[in_band & ~near_h]))

    detected = [10 * np.log10(float(pxx[np.abs(f - k * f0) <= HARMONIC_HALF_WIDTH_HZ].max()) / floor)
                >= THRESHOLD_DB if floor > 0 else False for k in ks]
    consec = 0
    for d in detected:
        if not d:
            break
        consec += 1

    ac = filtfilt(_B_BP, _A_BP, raw - raw.mean())[crop:-crop]
    noise = filtfilt(_B_HP, _A_HP, raw)[crop:-crop]
    return {"highest_harmonic_hz": consec * f0,
            "dc_mv": float(np.mean(raw[crop:-crop])) * 1000,
            "ac_rms_mv": float(np.sqrt(np.mean(ac ** 2))) * 1000,
            "snr_db": float(10 * np.log10(np.sum(ac ** 2) / np.sum(noise ** 2)))}


def channel_quality_by_recording(ppg_dir: str) -> pd.DataFrame:
    rows = []
    for skin, rep, hr, flow in iter_recordings():
        path = os.path.join(ppg_dir, recording_id(skin, rep, hr, flow) + ".csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for ch in ALL_CHANNELS:
            rows.append({"skin": skin, "replicate": rep, "hr": hr, "co_lmin": flow, "channel": ch,
                         **harmonic_metrics(df[ch].to_numpy(), hr / 60.0)})
    return pd.DataFrame(rows)


_S4_COLUMNS = [("dc_mv", "DC (mV)", 3), ("ac_rms_mv", "AC rms (mV)", 3),
               ("highest_harmonic_hz", "Highest harmonic ≥ 6 dB above the noise floor (Hz)", 1),
               ("snr_db", "SNR (dB)", 1)]


def _median_range(v: pd.Series, dec: int) -> str:
    f = (lambda x: f"{float(f'{x:.3g}'):g}") if dec == 3 else (lambda x: f"{x:.{dec}f}")
    return f"{f(v.median())} [{f(v.min())}, {f(v.max())}]"


def s4_table(rec: pd.DataFrame) -> pd.DataFrame:
    """Median [range] over the 27 recordings per channel x skin tone."""
    out = []
    for ch in ALL_CHANNELS:
        for skin in SKIN_TONES:
            g = rec[(rec.channel == ch) & (rec.skin == skin)]
            row = {"Channel": ch, "Skin tone": SKIN_LABELS[skin]}
            row.update({label: _median_range(g[col], dec) for col, label, dec in _S4_COLUMNS})
            out.append(row)
    return pd.DataFrame(out)
