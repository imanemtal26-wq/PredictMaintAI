
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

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


def evaluate(model, X_val, y_val):

    predictions = np.maximum(model.predict(X_val), 0)

    return {
        "MAE": float(mean_absolute_error(y_val, predictions)),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_val, predictions))
        ),
        "R2": float(r2_score(y_val, predictions)),
        "NASA_Score": nasa_score(y_val, predictions)
    }


def optimize_random_forest():

    print("===== OPTIMISATION RANDOM FOREST =====")
    print("Responsable : Safae Assal")

    train = pd.read_csv(DATA_DIR / "train_scaled.csv")
    val = pd.read_csv(DATA_DIR / "validation_scaled.csv")

    val = val[val["cycle"] >= 30].copy()

    features = [
        col for col in train.columns
        if col not in ["engine_id", "cycle", "RUL"]
    ]

    X_train = train[features]
    y_train = train["RUL"]

    X_val = val[features]
    y_val = val["RUL"]

    configurations = [
        {
            "n_estimators": 60,
            "max_depth": 8,
            "min_samples_leaf": 10,
            "max_features": "sqrt"
        },
        {
            "n_estimators": 80,
            "max_depth": 12,
            "min_samples_leaf": 15,
            "max_features": 0.5
        }
    ]

    original = joblib.load(
        MODELS_DIR / "random_forest.joblib"
    )

    best_model = original
    best_metrics = evaluate(original, X_val, y_val)
    best_name = "Random Forest initial"

    results = [{
        "configuration": best_name,
        **best_metrics
    }]

    for i, params in enumerate(configurations, 1):

        print(f"\nConfiguration {i} en cours...")

        model = RandomForestRegressor(
            **params,
            random_state=42,
            n_jobs=2
        )

        start = time.perf_counter()

        model.fit(X_train, y_train)

        duration = time.perf_counter() - start

        metrics = evaluate(model, X_val, y_val)

        results.append({
            "configuration": f"Configuration {i}",
            **metrics,
            "training_time": duration
        })

        print("RMSE :", metrics["RMSE"])
        print("MAE :", metrics["MAE"])
        print("NASA Score :", metrics["NASA_Score"])

        if (
            metrics["NASA_Score"],
            metrics["RMSE"]
        ) < (
            best_metrics["NASA_Score"],
            best_metrics["RMSE"]
        ):
            best_model = model
            best_metrics = metrics
            best_name = f"Configuration {i}"

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        DOCS_DIR / "random_forest_optimization.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODELS_DIR / "random_forest_optimized.joblib"
    )

    report = {
        "responsable": "Safae Assal",
        "best_configuration": best_name,
        "split": "validation",
        "observations": len(y_val),
        **best_metrics,
        "parameters": best_model.get_params()
    }

    with open(
        DOCS_DIR / "random_forest_optimized_metrics.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n===== COMPARAISON DES CONFIGURATIONS =====")
    print(comparison.to_string(index=False))

    print("\n===== MEILLEURE CONFIGURATION =====")
    print(best_name)

    for key, value in best_metrics.items():
        print(f"{key} : {value}")

    print("\nModele sauvegarde : random_forest_optimized.joblib")
    print("OPTIMISATION TERMINEE AVEC SUCCES")


if __name__ == "__main__":
    optimize_random_forest()
