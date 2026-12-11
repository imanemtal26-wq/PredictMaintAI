
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from train_baseline import nasa_score

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

MODELS_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)


def train_random_forest():

    print("===== PREDICTMAINTAI - RANDOM FOREST =====")
    print("Responsable : Safae Assal")

    train = pd.read_csv(
        DATA_DIR / "train_scaled.csv"
    )

    val = pd.read_csv(
        DATA_DIR / "validation_scaled.csv"
    )

    val = val[val["cycle"] >= 30].copy()

    features = [
        col for col in train.columns
        if col not in ["engine_id", "cycle", "RUL"]
    ]

    X_train = train[features]
    y_train = train["RUL"]

    X_val = val[features]
    y_val = val["RUL"]

    assert set(train["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )

    print("\n===== DONNEES =====")
    print("Train :", X_train.shape)
    print("Validation :", X_val.shape)
    print("Nombre de variables :", len(features))

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=2
    )

    print("\nEntrainement Random Forest en cours...")

    start = time.perf_counter()

    model.fit(X_train, y_train)

    duration = time.perf_counter() - start

    start_prediction = time.perf_counter()

    predictions = np.maximum(
        model.predict(X_val), 0
    )

    prediction_duration = (
        time.perf_counter() - start_prediction
    )

    metrics = {
        "model": "Random Forest",
        "responsable": "Safae Assal",
        "split": "validation",
        "observations": len(y_val),
        "MAE": float(
            mean_absolute_error(y_val, predictions)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_val, predictions))
        ),
        "R2": float(
            r2_score(y_val, predictions)
        ),
        "NASA_Score": nasa_score(y_val, predictions),
        "training_time": duration,
        "prediction_time": prediction_duration,
        "parameters": model.get_params()
    }

    joblib.dump(
        model,
        MODELS_DIR / "random_forest.joblib"
    )

    results = val[["engine_id", "cycle", "RUL"]].copy()

    results["RUL_predicted"] = predictions

    results.to_csv(
        DATA_DIR / "random_forest_validation.csv",
        index=False
    )

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        DOCS_DIR / "random_forest_importance.csv",
        index=False
    )

    with open(
        DOCS_DIR / "random_forest_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\n===== RESULTATS RANDOM FOREST =====")

    for key, value in metrics.items():
        print(f"{key} : {value}")

    print("\n===== TOP 10 VARIABLES =====")
    print(importance.head(10).to_string(index=False))

    print("\nModele sauvegarde : random_forest.joblib")
    print("Rapport : random_forest_metrics.json")
    print("RANDOM FOREST TERMINE AVEC SUCCES")


if __name__ == "__main__":
    train_random_forest()
