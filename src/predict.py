"""
Load model + scaler, generate predictions on most recent windows and write CSV for Tableau.
"""
import os
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
from .config import WINDOW_SIZE
from .dataset import build_sequences
from .utils import load_scaler
from sklearn.preprocessing import MinMaxScaler

MODEL_PATH = "artifacts/models/best_lstm.keras"
SCALER_PATH = "artifacts/scalers/features_scaler.pkl"
OUT_CSV = "artifacts/predictions.csv"

def load_artifacts():
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def predict_from_features(features_csv, feature_cols, horizon=1):
    model, scaler = load_artifacts()
    df = pd.read_csv(features_csv, parse_dates=["ds"])
    # scale
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.transform(df_scaled[feature_cols])
    X, y = build_sequences(df_scaled, group_keys=["store_id","product_id"], features=feature_cols, target_col="units_sold", window=WINDOW_SIZE)
    preds = model.predict(X).squeeze()
    # align predictions back to rows: the i-th sample corresponds to the group timeline item at position window + i
    # We'll produce predictions dataframe with ds, store_id, product_id, true, pred
    rows = []
    idx = 0
    for _, g in df.groupby(["store_id","product_id"]):
        if len(g) <= WINDOW_SIZE:
            continue
        for i in range(WINDOW_SIZE, len(g)):
            row = g.iloc[i].copy()
            row["y_true"] = row["units_sold"]
            row["y_pred"] = float(preds[idx])
            rows.append(row[["ds","store_id","product_id","y_true","y_pred"]])
            idx += 1
    pred_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    pred_df.to_csv(OUT_CSV, index=False)
    print("Wrote predictions to", OUT_CSV, pred_df.shape)
    return OUT_CSV

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", default="artifacts/features.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.features_csv)
    feature_cols = [c for c in df.columns if c not in ("ds","store_id","product_id","units_sold")]
    predict_from_features(args.features_csv, feature_cols)
