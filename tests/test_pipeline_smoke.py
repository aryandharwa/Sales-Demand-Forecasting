# small smoke test that runs ETL locally on sample CSV and ensures artifacts exist
import os
from src.etl import transform_features

def test_transform_creates_features():
    os.makedirs("artifacts", exist_ok=True)
    features_csv = transform_features("sample_data/sample_sales.csv", out_csv="artifacts/features_test.csv")
    assert os.path.exists(features_csv)
    import pandas as pd
    df = pd.read_csv(features_csv)
    assert "lag_1" in df.columns
