import pandas as pd

KEYS = ["Store", "Dept"]


def last_value(train, hold):
    """Predict the last observed weekly sales of each series, for every holdout week."""
    last = (train.sort_values("Date").groupby(KEYS)["Weekly_Sales"].last()
            .rename("pred").reset_index())
    out = hold.merge(last, on=KEYS, how="left")
    return out["pred"].fillna(0).to_numpy()


def same_week_last_year(train, hold):
    """Predict sales from the same week 52 weeks (364 days) earlier.
    Falls back to the last observed value, then to 0."""
    ly = train[KEYS + ["Date", "Weekly_Sales"]].copy()
    ly["Date"] = ly["Date"] + pd.Timedelta(days=364)
    ly = ly.rename(columns={"Weekly_Sales": "ly"})
    out = hold.merge(ly, on=KEYS + ["Date"], how="left")
    covered = out["ly"].notna().mean()
    fallback = last_value(train, hold)
    pred = out["ly"].fillna(pd.Series(fallback, index=out.index)).to_numpy()
    return pred, covered