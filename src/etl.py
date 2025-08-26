"""
ETL: extract from SQL, transform (features), load to local CSV for model training.
"""
from .db import run_query
from .features import add_time_features, add_holiday_flag, add_lags_and_rolls, fill_na_for_features
from .config import TARGET_COL
import os
import pandas as pd

DEFAULT_OUT = "artifacts/processed_daily.csv"

def extract_daily_sales(start_date, end_date, out_csv=DEFAULT_OUT, sql_path=None):
    if sql_path:
        with open(sql_path, "r") as f:
            sql = f.read()
    else:
        # fallback SQL if file not supplied
        sql = """
        SELECT
          sale_date::date AS ds,
          store_id,
          product_id,
          SUM(units_sold) AS units_sold,
          AVG(price) AS avg_price
        FROM sales
        WHERE sale_date BETWEEN :start_date AND :end_date
        GROUP BY sale_date::date, store_id, product_id
        ORDER BY ds, store_id, product_id;
        """
    df = run_query(sql, params={"start_date": start_date, "end_date": end_date})
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print("Wrote", out_csv, df.shape)
    return out_csv

def transform_features(input_csv, out_csv="artifacts/features.csv"):
    df = pd.read_csv(input_csv, parse_dates=["ds"])
    group_cols = ["store_id","product_id"]
    df = add_time_features(df, date_col="ds")
    df = add_holiday_flag(df, date_col="ds")
    df = add_lags_and_rolls(df, group_cols, target=TARGET_COL)
    df = fill_na_for_features(df)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print("Wrote features to", out_csv, df.shape)
    return out_csv

if __name__ == "__main__":
    # quick local pipeline using sample csv
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--use_local_csv", default="sample_data/sample_sales.csv")
    args = parser.parse_args()

    # If DB not available — use the sample CSV and write to artifacts/processed_daily.csv
    if args.use_local_csv:
        df = pd.read_csv(args.use_local_csv, parse_dates=["sale_date"])
        df = df.rename(columns={"sale_date":"ds"})
        # aggregate to daily product-store
        df_agg = df.groupby(["ds","store_id","product_id"], as_index=False).agg({"units_sold":"sum","price":"mean"})
        os.makedirs("artifacts", exist_ok=True)
        df_agg.to_csv("artifacts/processed_daily.csv", index=False)
        print("Wrote artifacts/processed_daily.csv")
        transform_features("artifacts/processed_daily.csv")
    else:
        extract_daily_sales(args.start, args.end)
        transform_features("artifacts/processed_daily.csv")
