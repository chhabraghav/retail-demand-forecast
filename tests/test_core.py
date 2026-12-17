import numpy as np
import pandas as pd

from src.baselines import same_week_last_year
from src.evaluate import FOLDS, split_fold, wmae
from src.features import build_features


def test_wmae_weights_holiday_weeks_five_times():
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([90.0, 80.0])  # misses of 10 and 20
    holiday = np.array([False, True])
    # (1*10 + 5*20) / (1 + 5) = 110 / 6
    assert abs(wmae(y_true, y_pred, holiday) - 110 / 6) < 1e-9


def test_split_never_mixes_past_and_future():
    dates = pd.date_range("2010-02-05", "2012-10-26", freq="7D")
    df = pd.DataFrame({"Store": 1, "Dept": 1, "Date": dates, "Weekly_Sales": 1.0, "IsHoliday": False})
    for fold in FOLDS:
        train, hold = split_fold(df, fold)
        assert train["Date"].max() < hold["Date"].min()


def test_same_week_last_year_uses_364_days_earlier():
    dates = pd.date_range("2011-01-07", periods=60, freq="7D")
    train = pd.DataFrame({"Store": 1, "Dept": 1, "Date": dates, "Weekly_Sales": np.arange(60.0)})
    hold = pd.DataFrame({"Store": [1], "Dept": [1], "Date": [dates[0] + pd.Timedelta(days=364)]})
    pred, _ = same_week_last_year(train, hold)
    assert pred[0] == 0.0  # the value from the very first week


def test_lag_52_matches_sales_52_weeks_earlier():
    dates = pd.date_range("2010-02-05", periods=70, freq="7D")
    train = pd.DataFrame({"Store": 1, "Dept": 1, "Date": dates,
                          "Weekly_Sales": np.arange(70.0), "IsHoliday": False})
    feats = pd.DataFrame({"Store": 1, "Date": dates, "Temperature": 50.0, "Fuel_Price": 3.0,
                          "MarkDown1": np.nan, "MarkDown2": np.nan, "MarkDown3": np.nan,
                          "MarkDown4": np.nan, "MarkDown5": np.nan, "CPI": 200.0,
                          "Unemployment": 8.0, "IsHoliday": False})
    stores = pd.DataFrame({"Store": [1], "Type": ["A"], "Size": [100000]})
    out = build_features(train, feats, stores).set_index("Date")
    row = out.iloc[60]
    assert row["lag_52"] == out.iloc[8]["Weekly_Sales"]
    assert np.isnan(out.iloc[10]["lag_52"])  # no history yet, so it must be empty