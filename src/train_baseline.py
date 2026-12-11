
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

MODELS_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)


def nasa_score(y_true, y_pred):

    errors = np.asarray(y_pred) - np.asarray(y_true)

    penalties = np.where(
        errors < 0,
        np.expm1(-errors / 13),
        np.expm1(errors / 10)
    )

    return float(penalties.sum())


def train_baseline():

    print("===== PREDICTMAINTAI - BASELINE =====")
    print("Responsable : Safae Assal")

    train = pd.read_csv(
        DATA_DIR / "train_scaled.csv"
    )

    val = pd.read_csv(
        DATA_DIR / "validation_scaled.csv"
    )

    # Evaluation sur les cycles eligibles au LSTM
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

    model = LinearRegression()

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
        "model": "Linear Regression",
        "responsable": "Safae Assal",
        "split": "validation",
        "observations": len(y_val),
        "MAE": float(
            mean_absolute_error(y_val, predictions)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_val, predictions))
        ),
        "R2": float(r2_score(y_val, predictions)),
        "NASA_Score": nasa_score(y_val, predictions),
        "training_time": duration,
        "prediction_time": prediction_duration
    }

    joblib.dump(
        model, MODELS_DIR / "baseline.joblib"
    )

    results = val[["engine_id", "cycle", "RUL"]].copy()
    results["RUL_predicted"] = predictions

    results.to_csv(
        DATA_DIR / "baseline_validation.csv",
        index=False
    )

    with open(
        DOCS_DIR / "baseline_metrics.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\n===== RESULTATS BASELINE =====")

    for key, value in metrics.items():
        print(f"{key} : {value}")

    print("\nModele sauvegarde : baseline.joblib")
    print("Rapport : baseline_metrics.json")
    print("BASELINE TERMINEE AVEC SUCCES")


if __name__ == "__main__":
    train_baseline()
