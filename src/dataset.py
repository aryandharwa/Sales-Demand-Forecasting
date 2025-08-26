"""
Create sequences for LSTM training.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
from .config import WINDOW_SIZE, TARGET_COL

def group_to_series(df, group_keys):
    # returns a list of DataFrames each containing one group's timeline
    groups = []
    for _, g in df.groupby(group_keys):
        g = g.sort_values("ds").reset_index(drop=True)
        groups.append(g)
    return groups

def build_sequences(df, group_keys=["store_id","product_id"], features=None, target_col=TARGET_COL, window=WINDOW_SIZE):
    X_list = []
    y_list = []
    groups = group_to_series(df, group_keys)
    for g in groups:
        values = g[features].values if features is not None else g.drop(columns=["ds"]+group_keys).values
        target = g[target_col].values
        if len(values) <= window:
            continue
        for i in range(window, len(values)):
            seq_x = values[i-window:i]
            seq_y = target[i]
            X_list.append(seq_x)
            y_list.append(seq_y)
    if not X_list:
        return None, None
    X = np.stack(X_list)
    y = np.array(y_list)
    return X, y

def fit_scaler_and_transform(df, feature_cols):
    scaler = MinMaxScaler()
    scaler.fit(df[feature_cols])
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.transform(df[feature_cols])
    return scaler, df_scaled

def save_numpy_artifacts(X, y, out_dir="artifacts"):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "X.npy"), X)
    np.save(os.path.join(out_dir, "y.npy"), y)
    print("Saved X.npy, y.npy")
