import numpy as np
import pandas as pd

# Two backtest folds: (last training date, first holdout date, last holdout date)
FOLDS = {
    "holiday_season": ("2011-10-28", "2011-11-04", "2012-01-27"),
    "summer_autumn": ("2012-07-20", "2012-07-27", "2012-10-26"),
}


def split_fold(df, name):
    """Chronological split: train strictly before the holdout, never random."""
    train_end, hold_start, hold_end = FOLDS[name]
    train = df[df["Date"] <= train_end]
    hold = df[(df["Date"] >= hold_start) & (df["Date"] <= hold_end)]
    return train, hold


def wmae(y_true, y_pred, is_holiday):
    """Weighted MAE from the Kaggle competition: holiday weeks count 5x."""
    w = np.where(is_holiday, 5, 1)
    return float(np.sum(w * np.abs(y_true - y_pred)) / np.sum(w))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))