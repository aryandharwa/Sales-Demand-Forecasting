"""
Train LSTM model with a simple manual grid search over hyperparameters.
Saves best model and scaler.
"""
import os
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error
from .config import WINDOW_SIZE, EPOCHS, BATCH_SIZE, MODEL_DIR
from .dataset import fit_scaler_and_transform, build_sequences
from .utils import save_scaler, ensure_dirs
import joblib

def build_lstm(input_shape, units=64, dropout=0.2):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(units, return_sequences=False),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def train_on_features(features_csv, feature_cols, hyperparams_grid=None):
    df = pd.read_csv(features_csv, parse_dates=["ds"])
    # scale features
    scaler, df_scaled = fit_scaler_and_transform(df, feature_cols)
    save_scaler(scaler, name="features_scaler.pkl")

    # build sequences
    X, y = build_sequences(df_scaled, group_keys=["store_id","product_id"], features=feature_cols, target_col="units_sold", window=WINDOW_SIZE)
    if X is None:
        raise RuntimeError("No sequences were built. Increase data or lower window.")

    # quick train/validation split using TimeSeriesSplit on samples (not groups) — ok for a simple baseline
    tscv = TimeSeriesSplit(n_splits=3)
    best = {"mape": float("inf")}
    ensure_dirs()
    if hyperparams_grid is None:
        hyperparams_grid = [
            {"units":64, "dropout":0.2, "epochs":EPOCHS},
            {"units":128, "dropout":0.2, "epochs":EPOCHS},
        ]

    for i, hp in enumerate(hyperparams_grid):
        mape_scores = []
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = build_lstm(input_shape=X_train.shape[1:], units=hp["units"], dropout=hp["dropout"])
            model.fit(X_train, y_train, epochs=hp["epochs"], batch_size=BATCH_SIZE, verbose=0)
            preds = model.predict(X_val).squeeze()
            mape = mean_absolute_percentage_error(y_val, preds)
            mape_scores.append(mape)

        avg_mape = float(np.mean(mape_scores))
        print(f"[HP {i}] units={hp['units']} dropout={hp['dropout']} -> MAPE={avg_mape:.4f}")
        if avg_mape < best["mape"]:
            best = {"mape": avg_mape, "hp": hp, "model": model}
            # save model
            model.save(os.path.join(MODEL_DIR, "best_lstm.keras"))
    # save metadata
    joblib.dump({"best_mape": best["mape"], "hp": best["hp"]}, os.path.join(MODEL_DIR, "train_meta.pkl"))
    print("Best MAPE:", best["mape"], "HP:", best["hp"])
    return best

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", default="artifacts/features.csv")
    args = parser.parse_args()

    # choose a reasonable feature set
    df = pd.read_csv(args.features_csv)
    # keep time, lags, rolls, price, holiday, weekday, month
    feature_cols = [c for c in df.columns if c not in ("ds","store_id","product_id","units_sold")]
    train_on_features(args.features_csv, feature_cols)
