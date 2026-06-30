"""
ECG Feature Extraction
-----------------------
Reduces a raw 180-sample ECG beat window down to a small set of
named, clinically-interpretable features (instead of opaque PCA
components), suitable for training/using a KNN arrhythmia classifier.

Run from cmd / VS Code terminal:
    python extract_ecg_features.py

Expects 'processed_ecg.csv' (180 raw sample columns + 'label') in the
same folder. Produces 'ecg_features.csv' with the named features below.

Named features extracted from each 180-point beat window:
  r_peak_amplitude     - max signal value (height of the R-peak)
  q_trough_amplitude    - min signal value (depth of the Q/S trough)
  peak_to_peak           - r_peak_amplitude - q_trough_amplitude (overall swing)
  mean_amplitude          - average signal value across the beat
  std_amplitude            - standard deviation (signal variability/noise)
  signal_energy             - sum of squared amplitudes (total beat energy)
  r_peak_position           - index (0-179) where the R-peak occurs (timing)
  mean_abs_slope             - average absolute point-to-point slope (steepness)
  skewness                    - asymmetry of the waveform shape
  kurtosis                     - "peakedness" / sharpness of the waveform
"""

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis as kurt

INPUT_PATH = "processed_ecg.csv"
OUTPUT_PATH = "ecg_features.csv"

FEATURE_NAMES = [
    "r_peak_amplitude",
    "q_trough_amplitude",
    "peak_to_peak",
    "mean_amplitude",
    "std_amplitude",
    "signal_energy",
    "r_peak_position",
    "mean_abs_slope",
    "skewness",
    "kurtosis",
]


def extract_features(window: np.ndarray) -> list:
    """Compute named features for a single ECG beat window (1D array)."""
    r_peak_amplitude = np.max(window)
    q_trough_amplitude = np.min(window)
    peak_to_peak = r_peak_amplitude - q_trough_amplitude
    mean_amplitude = np.mean(window)
    std_amplitude = np.std(window)
    signal_energy = np.sum(window ** 2)
    r_peak_position = int(np.argmax(window))
    mean_abs_slope = np.mean(np.abs(np.diff(window)))
    skewness = skew(window)
    kurtosis_val = kurt(window)

    return [
        r_peak_amplitude,
        q_trough_amplitude,
        peak_to_peak,
        mean_amplitude,
        std_amplitude,
        signal_energy,
        r_peak_position,
        mean_abs_slope,
        skewness,
        kurtosis_val,
    ]


def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded '{INPUT_PATH}': {df.shape[0]} beats x {df.shape[1]-1} raw samples")

    raw_cols = [c for c in df.columns if c != "label"]
    X_raw = df[raw_cols].values
    y = df["label"].values

    print("Extracting named features from each beat window...")
    feature_rows = [extract_features(row) for row in X_raw]

    out_df = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    out_df["label"] = y

    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {out_df.shape[0]} rows x {len(FEATURE_NAMES)} named features to '{OUTPUT_PATH}'")
    print("\nFeature preview:")
    print(out_df.head())
    print("\nFeature summary stats:")
    print(out_df[FEATURE_NAMES].describe().T[["mean", "std", "min", "max"]])


if __name__ == "__main__":
    main()
