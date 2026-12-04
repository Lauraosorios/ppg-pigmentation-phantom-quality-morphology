"""
templates.py -- pooled pulse templates per skin tone x heart rate x target
flow x channel (replicates pooled), stored as a small long-format table so the
template figures can be drawn without re-running pyPPG.
"""

import numpy as np
import pandas as pd

from ppgphantom.segmentation import pooled_template, resample_pulse


class TemplateCollector:
    """Accumulates resampled normalised pulses per (skin, hr, co_lmin, channel)."""

    def __init__(self):
        self._pulses = {}

    def add(self, skin: str, hr: int, flow: int, channel: str, ac_norms) -> None:
        stack = self._pulses.setdefault((skin, hr, flow, channel), [])
        stack.extend(resample_pulse(a) for a in ac_norms)

    def to_table(self) -> pd.DataFrame:
        frames = []
        for (skin, hr, flow, channel), pulses in self._pulses.items():
            med, p05, p95 = pooled_template(np.vstack(pulses))
            frames.append(pd.DataFrame({
                "skin": skin, "hr": hr, "co_lmin": flow, "channel": channel,
                "n_pulses": len(pulses), "point": np.arange(len(med)),
                "median": med, "p05": p05, "p95": p95,
            }))
        return pd.concat(frames, ignore_index=True)


DERIVATIVE_POINTS = 200


class DerivativeCollector:
    """Median pyPPG PPG and third-derivative (JPG) pulse and median sp / p1 / p2
    positions per (skin, hr, co_lmin), pooled over replicates (S4 Fig)."""

    def __init__(self):
        self._curves = {}
        self._fid = {}

    def add(self, skin: str, hr: int, flow: int, pulses: dict) -> None:
        x = np.linspace(0, 1, DERIVATIVE_POINTS)
        store = self._curves.setdefault((skin, hr, flow), {"ppg": [], "jpg": []})
        for sig in ("ppg", "jpg"):
            store[sig].extend(np.interp(x, np.linspace(0, 1, len(p)), p) for p in pulses[sig])
        fid = self._fid.setdefault((skin, hr, flow), {"sp_frac": [], "p1_frac": [], "p2_frac": []})
        for k in fid:
            fid[k].extend(pulses[k])

    def to_tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        x = np.linspace(0, 1, DERIVATIVE_POINTS)
        curves = [pd.DataFrame({"skin": skin, "hr": hr, "co_lmin": flow, "signal": sig, "x": x,
                                "median": np.median(np.vstack(v), axis=0), "n_pulses": len(v)})
                  for (skin, hr, flow), store in self._curves.items() for sig, v in store.items()]
        fids = pd.DataFrame([{"skin": skin, "hr": hr, "co_lmin": flow, "n_pulses": len(f["sp_frac"]),
                              **{k: float(np.median(v)) for k, v in f.items()}}
                             for (skin, hr, flow), f in self._fid.items()])
        return pd.concat(curves, ignore_index=True), fids
