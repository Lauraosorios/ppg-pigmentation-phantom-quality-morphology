"""
config.py -- protocol dimensions, processing parameters and default paths.

The dataset is not part of this repository. reproduce_all.py takes its
location from --data, else from the environment variable PPG_PHANTOM_DATA,
else from ./data (the folder that contains PPG/ and Pressure/).
"""

import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DATA_DIR = os.environ.get("PPG_PHANTOM_DATA", os.path.join(REPO_ROOT, "data"))
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs")

# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------

FS = 200                       # Hz, PPG (AFE4420) and decimated pressure
EDGE_CROP_SECONDS = 5          # removed from each end after zero-phase filtering
NOMINAL_RECORDING_SAMPLES = 65536   # acquisition buffer length; expected pulse count
                                    # = HR x (NOMINAL_RECORDING_SAMPLES / FS - 2 x EDGE_CROP_SECONDS)

# ---------------------------------------------------------------------------
# Filtering (zero-phase 4th-order Butterworth)
# ---------------------------------------------------------------------------

BP_LOW_HZ = 0.5                # AC band-pass lower cutoff
BP_HIGH_HZ = 8.0               # AC band-pass upper cutoff
DC_LP_HZ = 0.5                 # DC low-pass cutoff
HP_CUTOFF_HZ = 8.0             # noise high-pass cutoff
FILTER_ORDER = 4

# ---------------------------------------------------------------------------
# Protocol: 3 skin tones x 3 replicates x 3 heart rates x 3 target flows = 81
# ---------------------------------------------------------------------------

SKIN_TONES = ["P", "M", "D"]                 # ordered pale -> dark
SKIN_LABELS = {"P": "Pale", "M": "Medium", "D": "Dark"}
REPLICATES = [1, 2, 3]
HEART_RATES = [60, 90, 120]                  # bpm (pump rate)
TARGET_FLOWS = [5, 6, 7]                     # L/min (pump target flow)
HR_SEARCH_BOUNDS = {60: (45, 80), 90: (70, 115), 120: (100, 145)}   # bpm, pressure peak spacing

# Analysed channels. Transmittance GREEN is recorded but not analysed (see
# README); it is used only in the channel detectability figure and table.
CHANNELS = [
    "Reflectance RED",
    "Reflectance IR",
    "Reflectance GREEN",
    "Transmittance RED",
    "Transmittance IR",
]
ALL_CHANNELS = CHANNELS + ["Transmittance GREEN"]

# ---------------------------------------------------------------------------
# Trend analysis
# ---------------------------------------------------------------------------

ROUND_SIG = 10        # recording values rounded to 10 significant figures before ranking
N_BOOT = 10_000       # block-bootstrap resamples (states resampled with replacement)
BOOT_SEED = 20260514
ALPHA_Q = 0.05        # Benjamini-Hochberg q threshold
MDC_Z = 1.96          # MDC95 = MDC_Z * sqrt(2) * pooled within-condition SD


def recording_id(skin: str, rep: int, hr: int, flow: int) -> str:
    """File stem used throughout the dataset, e.g. 'DR1_60HR_5CO'
    (Dark, replicate 1, 60 bpm, 5 L/min target flow)."""
    return f"{skin}R{rep}_{hr}HR_{flow}CO"


def iter_recordings():
    """Yield (skin, rep, hr, flow) for all 81 recordings, always in the same order."""
    for skin in SKIN_TONES:
        for rep in REPLICATES:
            for hr in HEART_RATES:
                for flow in TARGET_FLOWS:
                    yield skin, rep, hr, flow
