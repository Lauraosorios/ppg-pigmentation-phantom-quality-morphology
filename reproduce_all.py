"""
reproduce_all.py -- regenerate every figure and table of the article that is
computed from the dataset.

    python reproduce_all.py --data <folder with PPG/ and Pressure/> [--outputs outputs]

Steps
  1. pyPPG fiducials, pulse segmentation, 9 SQIs and 38 morphology features for
     81 recordings x 5 channels (the longest step, typically more than an hour).
     Recording-level tables, pulse templates and pulse counts are written to
     <outputs>/intermediate/; --skip-extraction reuses them.
  2. Pressure per recording and per haemodynamic state.
  3. Signal level and harmonic content of all six channels.
  4. Page's L trend analysis over the 235 feature x channel combinations.
  5. Figures and tables, named after their article labels:
       Fig9.png, Fig10_reflectance.png, Fig10_transmittance.png, Fig11.png,
       Table3.csv, S1a_Fig.png, S1b_Fig.png, S2_Fig.png, S3a_Fig.png, S3b_Fig.png,
       S4_Fig.png, S2_Table.csv, S4_Table.csv, S5_Table.csv, S6_Table.xlsx, S7_Table.csv
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import (DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, CHANNELS, FS, EDGE_CROP_SECONDS,   # noqa: E402
                    NOMINAL_RECORDING_SAMPLES, iter_recordings, recording_id)
from ppgphantom.features import MORPHOLOGY_FEATURES, feature_table                          # noqa: E402

META = ["skin", "replicate", "hr", "co_lmin", "channel"]
S2_FIG_RECORDING = ("P", 1, 60, 5)          # recording shown in S2 Fig
S4_FIG_CHANNEL = "Reflectance RED"          # channel shown in S4 Fig


# =============================================================================
# Step 1: pyPPG extraction
# =============================================================================

def extract(ppg_dir: str, out_dir: str) -> None:
    from ppgphantom.pyppg_features import extract_recording_channel, load_recording
    from ppgphantom.sqi import compute_sqi, SQI_LABELS
    from ppgphantom.templates import TemplateCollector, DerivativeCollector
    from ppgphantom.figures import S4_STATES

    morph_frames, sqi_rows, count_rows = [], [], []
    templates, derivatives = TemplateCollector(), DerivativeCollector()
    t0 = time.time()
    recordings = list(iter_recordings())
    for i, (skin, rep, hr, flow) in enumerate(recordings, 1):
        rid = recording_id(skin, rep, hr, flow)
        df = load_recording(ppg_dir, skin, rep, hr, flow)
        if df is None:
            print(f"  [missing] {rid}")
            continue
        for channel in CHANNELS:
            capture = channel == S4_FIG_CHANNEL and (hr, flow) in S4_STATES
            morph, segs, deriv = extract_recording_channel(df[channel].to_numpy(), f"{rid}_{channel}", fs=FS,
                                                           capture_derivatives=capture)
            if morph is None:
                print(f"  {rid} {channel}: no pulses")
                continue
            meta = {"skin": skin, "replicate": rep, "hr": hr, "co_lmin": flow, "channel": channel}
            for j, col in enumerate(META):
                morph.insert(j, col, meta[col])
            morph_frames.append(morph)
            sqi_mat = compute_sqi(segs, fs=FS)[0]
            sqi_rows.append({**meta, "n_beats": sqi_mat.shape[0],
                             **dict(zip(SQI_LABELS, np.nanmedian(sqi_mat, axis=0)))})
            count_rows.append({**meta, "n_pulses": len(segs)})
            templates.add(skin, hr, flow, channel, [s.ac_norm for s in segs])
            if capture:
                derivatives.add(skin, hr, flow, deriv)
        el = time.time() - t0
        print(f"  [{i}/{len(recordings)}] {rid}  {el / 60:.1f} min, ~{el / i * (len(recordings) - i) / 60:.0f} min left",
              flush=True)

    if not morph_frames:
        sys.exit(f"No recordings found in {ppg_dir} -- check --data (see README).")
    os.makedirs(out_dir, exist_ok=True)
    beat_morph = pd.concat(morph_frames, ignore_index=True)
    rec_morph = beat_morph.groupby(META, sort=False).median(numeric_only=True).reset_index()
    rec_morph.to_csv(os.path.join(out_dir, "recording_morphology_table.csv"), index=False)
    pd.DataFrame(sqi_rows).to_csv(os.path.join(out_dir, "recording_sqi_table.csv"), index=False)
    templates.to_table().to_csv(os.path.join(out_dir, "pulse_templates.csv"), index=False)
    curves, fids = derivatives.to_tables()
    curves.to_csv(os.path.join(out_dir, "s4_pulse_curves.csv"), index=False)
    fids.to_csv(os.path.join(out_dir, "s4_fiducials.csv"), index=False)

    counts = pd.DataFrame(count_rows)
    window_s = NOMINAL_RECORDING_SAMPLES / FS - 2 * EDGE_CROP_SECONDS
    counts["expected_pulses"] = (counts["hr"] / 60 * window_s).round(1)
    counts["pct_of_expected"] = (100 * counts["n_pulses"] / counts["expected_pulses"]).round(1)
    counts.to_csv(os.path.join(out_dir, "pulse_counts.csv"), index=False)


# =============================================================================
# Steps 2-5
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA_DIR, help="dataset folder containing PPG/ and Pressure/")
    ap.add_argument("--outputs", default=DEFAULT_OUTPUT_DIR, help="output folder")
    ap.add_argument("--skip-extraction", action="store_true",
                    help="reuse <outputs>/intermediate/ from a previous run instead of running pyPPG")
    args = ap.parse_args()

    ppg_dir, pressure_dir = os.path.join(args.data, "PPG"), os.path.join(args.data, "Pressure")
    out, inter = args.outputs, os.path.join(args.outputs, "intermediate")
    for d in (ppg_dir, pressure_dir):
        if not os.path.isdir(d):
            sys.exit(f"Not found: {d} -- set --data to the folder with PPG/ and Pressure/ (see README).")
    os.makedirs(inter, exist_ok=True)

    from ppgphantom import trend, tables, figures, haemodynamics, channel_quality

    if not args.skip_extraction:
        print("Step 1: pyPPG extraction")
        extract(ppg_dir, inter)
    morph_df = pd.read_csv(os.path.join(inter, "recording_morphology_table.csv"))
    sqi_df = pd.read_csv(os.path.join(inter, "recording_sqi_table.csv"))
    features = feature_table()

    print("Step 2: pressure")
    pressure = haemodynamics.pressure_by_recording(pressure_dir)
    pressure.to_csv(os.path.join(inter, "pressure_by_recording.csv"), index=False)
    haemodynamics.s2_table(pressure).to_csv(os.path.join(out, "S2_Table.csv"), index=False, encoding="utf-8-sig")

    print("Step 3: channel signal level and harmonic content")
    quality = channel_quality.channel_quality_by_recording(ppg_dir)
    quality.to_csv(os.path.join(inter, "channel_quality_by_recording.csv"), index=False)
    channel_quality.s4_table(quality).to_csv(os.path.join(out, "S4_Table.csv"), index=False, encoding="utf-8-sig")

    print("Step 4: trend analysis")
    res = trend.run_trend_analysis(features, morph_df, sqi_df)
    res.to_csv(os.path.join(inter, "trend_results.csv"), index=False)

    print("Step 5: tables and figures")
    tables.table3(res).to_csv(os.path.join(out, "Table3.csv"), index=False, encoding="utf-8-sig")
    tables.s5_table(res, morph_df, sqi_df, features).to_csv(os.path.join(out, "S5_Table.csv"), index=False,
                                                            encoding="utf-8-sig")
    tables.write_xlsx(tables.s6_table(res), os.path.join(out, "S6_Table.xlsx"), "S6 Table")
    tables.s7_table(res).to_csv(os.path.join(out, "S7_Table.csv"), index=False, encoding="utf-8-sig")

    tpl = pd.read_csv(os.path.join(inter, "pulse_templates.csv"))
    for skin, name in (("D", "Fig9"), ("P", "S1a_Fig"), ("M", "S1b_Fig")):
        figures.plot_templates(tpl, skin, os.path.join(out, f"{name}.png"))
    for mode in ("Reflectance", "Transmittance"):
        figures.plot_sqi_by_skin(sqi_df, mode, os.path.join(out, f"Fig10_{mode.lower()}.png"))
    figures.plot_tier_summary(res, tables.GREEN_NONORDERED_FEATURES, os.path.join(out, "Fig11.png"))
    skin, rep, hr, flow = S2_FIG_RECORDING
    figures.plot_example_signals(pd.read_csv(os.path.join(ppg_dir, recording_id(skin, rep, hr, flow) + ".csv")),
                                 skin, rep, hr, flow, os.path.join(out, "S2_Fig.png"))
    for mode, tag in (("Reflectance", "S3a"), ("Transmittance", "S3b")):
        figures.plot_morphology_boxplots(morph_df, mode, MORPHOLOGY_FEATURES, os.path.join(out, f"{tag}_Fig.png"))
    figures.plot_pulse_derivatives(pd.read_csv(os.path.join(inter, "s4_pulse_curves.csv")),
                                   pd.read_csv(os.path.join(inter, "s4_fiducials.csv")),
                                   trend.round_table(morph_df), S4_FIG_CHANNEL, os.path.join(out, "S4_Fig.png"))

    # ---- summary
    sig = res["page_q_fdr_bh"] < 0.05
    print(f"\n{len(res)} feature x channel combinations; q < 0.05: {int(sig.sum())}")
    print("Tiers:", res["tier"].value_counts().to_dict())
    print("q < 0.05 by family:", res[sig]["feature_family"].value_counts().to_dict())
    counts = pd.read_csv(os.path.join(inter, "pulse_counts.csv"))
    tot = counts.groupby(["skin", "channel"])["n_pulses"].sum()
    print(f"Pulses detected per recording: {counts['pct_of_expected'].min():.1f}-"
          f"{counts['pct_of_expected'].max():.1f}% of expected; retained per skin tone x channel: "
          f"{tot.min():,}-{tot.max():,}")
    print(f"Outputs in {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
