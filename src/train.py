import argparse
import os

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from src.baselines import same_week_last_year
from src.evaluate import FOLDS, mae, split_fold, wmae
from src.features import FEATURE_COLS, build_features

DATA_DIR = "data/raw/"


def fit_model(a, params):
    """Train LightGBM on a feature table `a` (already restricted to training dates)."""
    model = lgb.LGBMRegressor(**params)
    model.fit(
        a[FEATURE_COLS],
        a["Weekly_Sales"].clip(lower=0),
        sample_weight=np.where(a["IsHoliday"] == 1, 5, 1),
        categorical_feature=["Store", "Dept"],
    )
    return model


def run(run_name, params, save_final):
    train_raw = pd.read_csv(DATA_DIR + "train.csv", parse_dates=["Date"])
    features = pd.read_csv(DATA_DIR + "features.csv", parse_dates=["Date"])
    stores = pd.read_csv(DATA_DIR + "stores.csv")
    df = build_features(train_raw, features, stores)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("walmart-demand")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        scores = {"lgbm": [], "blend": [], "baseline": []}
        for fold in FOLDS:
            a, ho = split_fold(df, fold)
            raw_a, raw_ho = split_fold(train_raw, fold)
            model = fit_model(a, params)
            p = model.predict(ho[FEATURE_COLS])
            base, _ = same_week_last_year(raw_a, raw_ho)
            blend = 0.5 * p + 0.5 * base
            y, h = ho["Weekly_Sales"].to_numpy(), ho["IsHoliday"].to_numpy()
            for name, pred in [("lgbm", p), ("blend", blend), ("baseline", base)]:
                s = wmae(y, pred, h)
                scores[name].append(s)
                mlflow.log_metric(f"{fold}_wmae_{name}", s)
        for name, vals in scores.items():
            mlflow.log_metric(f"mean_wmae_{name}", float(np.mean(vals)))
        print({k: round(float(np.mean(v))) for k, v in scores.items()})

        if save_final:
            final = fit_model(df, params)
            os.makedirs("models", exist_ok=True)
            path = "models/lgbm.txt"
            final.booster_.save_model(path)
            mlflow.log_artifact(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run")
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--learning-rate", type=float, default=0.08)
    ap.add_argument("--num-leaves", type=int, default=63)
    ap.add_argument("--final", action="store_true", help="also train on all data and save the model")
    args = ap.parse_args()
    params = dict(
        objective="regression_l1",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        random_state=0,
        verbose=-1,
    )
    run(args.name, params, args.final)