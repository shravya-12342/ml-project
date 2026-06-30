"""
Wearable ECG Anomaly Detection - CLI Prediction Tool (Named Features)
-------------------------------------------------------------------------
Loads the trained KNN model and classifies an ECG heartbeat as
Normal or Anomalous (Arrhythmia), using 10 named, clinically meaningful
features instead of raw 180-point signals or opaque PCA components.

Run from cmd / VS Code terminal:
    python predict_ecg_cli.py

Place these files in the SAME folder as this script:
    knn_ecg_model.pkl     (required - trained KNN model)
    feature_scaler.pkl    (required - StandardScaler fit on the 10 features)

Two input modes are supported:

  MODE 1 - Raw ECG beat window (recommended for real wearable use):
           enter the 180 raw amplitude readings of one heartbeat segment.
           The tool automatically computes the 10 named features from it
           (R-peak amplitude, signal energy, etc.) before predicting.

  MODE 2 - Enter the 10 named features yourself, one at a time, if you
           already have them computed (e.g. from another tool).
"""

import os
import sys
import numpy as np
import joblib
from scipy.stats import skew, kurtosis as kurt

MODEL_PATH = "knn_ecg_model.pkl"
SCALER_PATH = "feature_scaler.pkl"

N_RAW_SAMPLES = 180

# Feature name -> (prompt label, short description)
FEATURES = [
    ("r_peak_amplitude",   "R-peak amplitude (highest point of the beat)"),
    ("q_trough_amplitude", "Q/S trough amplitude (lowest point of the beat)"),
    ("peak_to_peak",       "Peak-to-peak amplitude (overall signal swing)"),
    ("mean_amplitude",     "Mean amplitude (average signal level)"),
    ("std_amplitude",      "Amplitude standard deviation (signal variability)"),
    ("signal_energy",      "Signal energy (sum of squared amplitudes)"),
    ("r_peak_position",    "R-peak position (sample index 0-179, timing of the peak)"),
    ("mean_abs_slope",     "Mean absolute slope (average steepness between points)"),
    ("skewness",           "Skewness (asymmetry of the waveform)"),
    ("kurtosis",           "Kurtosis (sharpness/peakedness of the waveform)"),
]
FEATURE_NAMES = [f[0] for f in FEATURES]

LABELS = {0: "Normal beat", 1: "Anomalous beat (possible arrhythmia)"}


def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"ERROR: '{MODEL_PATH}' not found. Place the trained model next to this script.")
    if not os.path.exists(SCALER_PATH):
        sys.exit(f"ERROR: '{SCALER_PATH}' not found. Place the fitted scaler next to this script.")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def compute_named_features(window: np.ndarray) -> dict:
    """Compute the 10 named features from a raw 180-point ECG beat window."""
    return {
        "r_peak_amplitude": np.max(window),
        "q_trough_amplitude": np.min(window),
        "peak_to_peak": np.max(window) - np.min(window),
        "mean_amplitude": np.mean(window),
        "std_amplitude": np.std(window),
        "signal_energy": np.sum(window ** 2),
        "r_peak_position": int(np.argmax(window)),
        "mean_abs_slope": np.mean(np.abs(np.diff(window))),
        "skewness": skew(window),
        "kurtosis": kurt(window),
    }


def read_float_list(prompt, expected_len):
    while True:
        raw = input(prompt).strip()
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip() != ""]
        if len(parts) != expected_len:
            print(f"  -> Expected {expected_len} values, got {len(parts)}. Please try again.\n")
            continue
        try:
            return [float(p) for p in parts]
        except ValueError:
            print("  -> Could not parse one or more values as numbers. Please try again.\n")


def mode_raw_window():
    print("\n--- MODE 1: Raw ECG beat window input ---")
    print(f"Enter {N_RAW_SAMPLES} comma-separated amplitude readings for ONE heartbeat")
    print("segment, in the order captured from the wearable sensor.")
    print("Example (first few of 180 values shown):")
    print("  -0.215, -0.225, -0.215, -0.215, -0.215, ... , -0.39\n")
    values = read_float_list("ECG window values: ", N_RAW_SAMPLES)
    window = np.array(values)
    feats = compute_named_features(window)
    print("\nComputed features from your signal:")
    for name, desc in FEATURES:
        print(f"  {name:20s} = {feats[name]:.4f}   ({desc})")
    return np.array([feats[name] for name in FEATURE_NAMES]).reshape(1, -1)


def mode_named_features():
    print("\n--- MODE 2: Named feature input ---")
    print("Enter each value when prompted (one ECG beat's worth of features):\n")
    values = []
    for name, desc in FEATURES:
        while True:
            raw = input(f"  {name} [{desc}]: ").strip()
            try:
                values.append(float(raw))
                break
            except ValueError:
                print("    -> Please enter a numeric value.")
    return np.array(values).reshape(1, -1)


def choose_mode():
    print("\nHow would you like to provide input?")
    print("  1) Raw 180-point ECG beat window (auto-computes features)")
    print("  2) Enter the 10 named features directly")
    while True:
        choice = input("Choose 1 or 2: ").strip()
        if choice in ("1", "2"):
            return choice
        print("  -> Please enter 1 or 2.")


def main():
    print("=" * 65)
    print(" Wearable ECG Anomaly Detection - KNN Classifier (CLI)")
    print(" Named-feature model: classifies a heartbeat as Normal/Arrhythmia")
    print("=" * 65)

    model, scaler = load_artifacts()

    while True:
        choice = choose_mode()
        X_input = mode_raw_window() if choice == "1" else mode_named_features()

        X_scaled = scaler.transform(X_input)
        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]

        print("\n--------- RESULT ---------")
        print(f"Prediction : {LABELS[pred]}")
        print(f"Confidence : Normal={proba[0]*100:.1f}%  |  Arrhythmia={proba[1]*100:.1f}%")
        print("---------------------------\n")

        again = input("Classify another beat? (y/n): ").strip().lower()
        if again != "y":
            print("Exiting. Stay healthy!")
            break


if __name__ == "__main__":
    main()
