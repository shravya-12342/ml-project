"""
KNN Classifier for Wearable ECG Anomaly Detection (Named Features Version)
----------------------------------------------------------------------------
Trains on 10 named, interpretable ECG beat features (instead of opaque
PCA components) - see extract_ecg_features.py for how they're computed.

Run from cmd / VS Code terminal:
    python train_knn_named_features.py

Expects 'ecg_features.csv' in the same folder.
Saves the trained model as 'knn_ecg_model.pkl' and the fitted scaler as
'feature_scaler.pkl' (needed to scale new inputs the same way at
prediction time).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib

FEATURES_PATH = "ecg_features.csv"
MODEL_OUT = "knn_ecg_model.pkl"
SCALER_OUT = "feature_scaler.pkl"
VAL_SIZE = 0.2
RANDOM_STATE = 42
K_RANGE = range(1, 21)


def main():
    df = pd.read_csv(FEATURES_PATH)
    feature_names = [c for c in df.columns if c != "label"]
    print(f"Loaded '{FEATURES_PATH}': {df.shape[0]} rows, features: {feature_names}")
    print(f"Class balance:\n{df['label'].value_counts(normalize=True)}\n")

    X = df[feature_names]
    y = df["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Scale named features (still required for KNN distances to be fair
    # across features with very different ranges, e.g. signal_energy vs skewness)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    print("Tuning k...\n")
    best_k, best_f1 = None, -1
    for k in K_RANGE:
        model = KNeighborsClassifier(n_neighbors=k, weights="distance")
        model.fit(X_train_s, y_train)
        preds = model.predict(X_val_s)
        f1 = f1_score(y_val, preds)
        print(f"k={k:2d} | val F1={f1:.4f}")
        if f1 > best_f1:
            best_k, best_f1 = k, f1

    print(f"\nBest k = {best_k} (val F1={best_f1:.4f})")

    best_model = KNeighborsClassifier(n_neighbors=best_k, weights="distance")
    best_model.fit(X_train_s, y_train)
    val_preds = best_model.predict(X_val_s)

    print("\nValidation classification report:")
    print(classification_report(y_val, val_preds, target_names=["Normal", "Arrhythmia"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_val, val_preds))

    # Retrain on full data with best k
    X_full_s = scaler.fit_transform(X)
    final_model = KNeighborsClassifier(n_neighbors=best_k, weights="distance")
    final_model.fit(X_full_s, y)

    joblib.dump(final_model, MODEL_OUT)
    joblib.dump(scaler, SCALER_OUT)
    print(f"\nSaved model -> '{MODEL_OUT}'")
    print(f"Saved scaler -> '{SCALER_OUT}'")


if __name__ == "__main__":
    main()
