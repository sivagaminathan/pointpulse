"""Train the winning XGBoost fare model and export artifact to models/model.bin."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.download_data import OUTPUT_PATH as DEFAULT_DATA_PATH
from src.download_data import main as download_main

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.bin"
RANDOM_STATE = 42

FEATURE_COLS = [
    "origin",
    "destination",
    "airline",
    "cabin_class",
    "stops",
    "is_nonstop",
    "is_basic_economy",
    "is_refundable",
    "days_to_departure",
    "departure_month",
    "day_of_week",
    "departure_hour",
    "duration_minutes",
    "distance_miles",
    "seats_remaining",
]


def evaluate_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Compute dollar-space RMSE, MAE, MdAPE (%), and PPE20 (%)."""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    ape = np.abs(y_true - y_pred) / np.clip(y_true, 1e-6, None)
    mdape = float(np.median(ape) * 100.0)
    ppe20 = float(np.mean(ape <= 0.20) * 100.0)
    return {"rmse": rmse, "mae": mae, "mdape_pct": mdape, "ppe20_pct": ppe20}


def build_route_stats(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Compute historical fare quantiles per origin-destination route for API comps."""
    grouped = df.groupby(["origin", "destination"])["price"]
    stats: dict[str, dict[str, float | int]] = {}
    for (orig, dest), series in grouped:
        stats[f"{orig}-{dest}"] = {
            "median": round(float(series.median()), 2),
            "p25": round(float(series.quantile(0.25)), 2),
            "p75": round(float(series.quantile(0.75)), 2),
            "count": int(series.count()),
        }
    return stats


def train_and_save(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, float]:
    """Train DictVectorizer + XGBRegressor on 80% full_train and evaluate on 20% test."""
    if not data_path.exists():
        print(f"Dataset not found at {data_path}; running downloader...")
        download_main(data_path)

    df = pd.read_csv(data_path)
    df_full_train, df_test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE
    )

    dv = DictVectorizer(sparse=True)
    X_train = dv.fit_transform(df_full_train[FEATURE_COLS].to_dict(orient="records"))
    y_train = np.log1p(df_full_train["price"].values)

    X_test = dv.transform(df_test[FEATURE_COLS].to_dict(orient="records"))
    y_test = np.log1p(df_test["price"].values)

    model = XGBRegressor(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    test_preds_log = model.predict(X_test)
    metrics = evaluate_predictions(y_test, test_preds_log)

    route_stats = build_route_stats(df)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "dv": dv,
        "model": model,
        "feature_cols": FEATURE_COLS,
        "route_stats": route_stats,
        "metrics": metrics,
    }
    with open(model_path, "wb") as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Saved model artifact to {model_path} ({size_mb:.2f} MB)")
    print(
        f"Test Metrics -> RMSE: ${metrics['rmse']:.2f} | MAE: ${metrics['mae']:.2f} | "
        f"MdAPE: {metrics['mdape_pct']:.2f}% | PPE20: {metrics['ppe20_pct']:.2f}%"
    )
    return metrics


if __name__ == "__main__":
    train_and_save()
