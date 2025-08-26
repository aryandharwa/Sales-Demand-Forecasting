import os

DB_URL = os.environ.get("DB_URL", "sqlite:///./sample_data/sample_sales.db")  # optional
# When using Postgres: export DB_URL=postgresql+psycopg2://user:pass@host:5432/dbname

ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")
MODEL_DIR = f"{ARTIFACT_DIR}/models"
SCALER_DIR = f"{ARTIFACT_DIR}/scalers"

# model defaults
WINDOW_SIZE = int(os.environ.get("WINDOW_SIZE", 28))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
EPOCHS = int(os.environ.get("EPOCHS", 30))
TARGET_COL = "units_sold"
