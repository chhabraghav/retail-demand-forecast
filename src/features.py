import numpy as np
import pandas as pd

KEYS = ["Store", "Dept"]
MIN_LAG = 14  # longest forecast horizon is 14 weeks, so every lag must be >= 14


def _lag_features(sales, through):
    """Lagged sales per series, built on a complete weekly grid that runs up to `through`."""
    wide = sales.pivot_table(index="Date", columns=KEYS, values="Weekly_Sales")
    end = max(wide.index.max(), through)
    wide = wide.reindex(pd.date_range(wide.index.min(), end, freq="7D"))
    wide.index.name = "Date"
    feats = {
        "lag_14": wide.shift(14),
        "lag_26": wide.shift(26),
        "lag_51": wide.shift(51),
        "lag_52": wide.shift(52),
        "lag_53": wide.shift(53),
        "mean_14_25": wide.shift(14).rolling(12, min_periods=4).mean(),
    }
    parts = []
    for name, w in feats.items():
        s = w.stack(KEYS, future_stack=True).rename(name)
        parts.append(s)
    out = pd.concat(parts, axis=1).reset_index()
    return out


def _calendar_features(d):
    out = pd.DataFrame(index=d.index)
    out["week_of_year"] = d.dt.isocalendar().week.astype(int)
    out["month"] = d.dt.month
    xmas = pd.to_datetime(d.dt.year.astype(str) + "-12-25")
    out["days_to_xmas"] = (xmas - d).dt.days
    out["is_thanksgiving_week"] = ((d.dt.month == 11) & d.dt.day.between(22, 28)).astype(int)
    return out


def build_features(train_file_df, features_df, stores_df, future_df=None):
    """Build one feature table for ALL dates (train and holdout together).
    Lags are >= 14 weeks, so a holdout row never sees sales after the forecast origin.
    `future_df` (optional) holds future Store/Dept/Date/IsHoliday rows to forecast."""
    base = train_file_df
    if future_df is not None:
        base = pd.concat([train_file_df, future_df[list(train_file_df.columns)]], ignore_index=True)
    df = base.merge(features_df.drop(columns="IsHoliday"), on=["Store", "Date"], how="left")
    df = df.merge(stores_df, on="Store", how="left")
    df = df.merge(_lag_features(train_file_df, base["Date"].max()), on=KEYS + ["Date"], how="left")
    df = pd.concat([df, _calendar_features(df["Date"])], axis=1)
    md = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
    df["has_markdown"] = df[md].notna().any(axis=1).astype(int)
    df[md] = df[md].fillna(0)
    df["Type"] = df["Type"].map({"A": 0, "B": 1, "C": 2})
    df["IsHoliday"] = df["IsHoliday"].astype(int)
    return df


FEATURE_COLS = [
    "Store", "Dept", "Type", "Size", "IsHoliday",
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5", "has_markdown",
    "lag_14", "lag_26", "lag_51", "lag_52", "lag_53", "mean_14_25",
    "week_of_year", "month", "days_to_xmas", "is_thanksgiving_week",
]