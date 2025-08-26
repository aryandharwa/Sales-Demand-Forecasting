import pandas as pd
import numpy as np
from pandas.tseries.holiday import USFederalHolidayCalendar
from dateutil.relativedelta import relativedelta

def add_time_features(df, date_col="ds"):
    df[date_col] = pd.to_datetime(df[date_col])
    df["dayofweek"] = df[date_col].dt.weekday
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["weekofyear"] = df[date_col].dt.isocalendar().week.astype(int)
    return df

def add_holiday_flag(df, date_col="ds"):
    cal = USFederalHolidayCalendar()
    holidays = cal.holidays(start=df[date_col].min(), end=df[date_col].max())
    df["is_holiday"] = df[date_col].isin(holidays).astype(int)
    return df

def add_lags_and_rolls(df, group_cols, target="units_sold", lags=(1,7,14), rolls=(7,14)):
    df = df.sort_values(group_cols + ["ds"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_cols)[target].shift(lag)
    for r in rolls:
        df[f"roll_mean_{r}"] = df.groupby(group_cols)[target].shift(1).rolling(r).mean().reset_index(level=group_cols, drop=True)
        df[f"roll_std_{r}"] = df.groupby(group_cols)[target].shift(1).rolling(r).std().reset_index(level=group_cols, drop=True)
    return df

def fill_na_for_features(df):
    # simple forward/backfill for windowing
    df = df.fillna(0)
    return df
