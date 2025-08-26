import os
import joblib
from .config import MODEL_DIR, SCALER_DIR

def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(SCALER_DIR, exist_ok=True)

def save_scaler(scaler, name="scaler.pkl"):
    ensure_dirs()
    path = os.path.join(SCALER_DIR, name)
    joblib.dump(scaler, path)
    print("Saved scaler to", path)
    return path

def load_scaler(path):
    return joblib.load(path)

