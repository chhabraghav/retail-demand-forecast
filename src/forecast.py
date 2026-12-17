import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baselines import same_week_last_year
from src.features import FEATURE_COLS, build_features

HORIZON_WEEKS = 14  # features use lags >= 14 weeks, so we can forecast 14 weeks ahead
DATA_DIR = "data/raw/"
MODEL_PATH = "models/lgbm.txt"


class Forecaster:
    """Loads the data and model once, and precomputes forecasts for the next 14 weeks."""

    def __init__(self, data_dir=DATA_DIR, model_path=MODEL_PATH, model=None):
        train = pd.read_csv(data_dir + "train.csv", parse_dates=["Date"])
        features = pd.read_csv(data_dir + "features.csv", parse_dates=["Date"])
        stores = pd.read_csv(data_dir + "stores.csv")

        self.origin = train["Date"].max()
        future = self._future_frame(train, features)
        df = build_features(train, features, stores, future_df=future)
        fut = df[df["Date"] > self.origin].reset_index(drop=True)

        if model is None:
            model = lgb.Booster(model_file=model_path)
        fut["model"] = model.predict(fut[FEATURE_COLS])
        base, _ = same_week_last_year(train, fut[["Store", "Dept", "Date"]])
        fut["baseline"] = base
        fut["forecast"] = (0.5 * fut["model"] + 0.5 * fut["baseline"]).clip(lower=0)
        self.table = fut[["Store", "Dept", "Date", "model", "baseline", "forecast"]]

    def _future_frame(self, train, features):
        recent = train.loc[train["Date"] > self.origin - pd.Timedelta(weeks=8), ["Store", "Dept"]]
        recent = recent.drop_duplicates()
        dates = pd.DataFrame({"Date": [self.origin + pd.Timedelta(weeks=k)
                                       for k in range(1, HORIZON_WEEKS + 1)]})
        fut = recent.merge(dates, how="cross")
        hol = features[["Store", "Date", "IsHoliday"]]
        fut = fut.merge(hol, on=["Store", "Date"], how="left")
        fut["IsHoliday"] = fut["IsHoliday"].fillna(False).astype(bool)
        fut["Weekly_Sales"] = np.nan
        return fut

    def series(self, store, dept):
        t = self.table
        return t[(t["Store"] == store) & (t["Dept"] == dept)]

    def one(self, store, dept, date):
        t = self.series(store, dept)
        return t[t["Date"] == pd.Timestamp(date)]