
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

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


def evaluate_models():

    print("===== PREDICTMAINTAI - EVALUATION FINALE =====")
    print("Responsable : Safae Assal")

    test = pd.read_csv(DATA_DIR / "test_scaled.csv")
    rul = pd.read_csv(DATA_DIR / "rul_test.csv")

    print("\n===== DONNEES DE TEST =====")
    print("Observations :", len(test))
    print("Moteurs :", test["engine_id"].nunique())
    print("Valeurs RUL :", len(rul))

    # Dernier cycle observe de chaque moteur
    last_cycles = (
        test.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )

    assert len(last_cycles) == 100
    assert len(rul) == 100

    # Verification de l'ordre des moteurs
    np.testing.assert_array_equal(
        last_cycles["engine_id"].to_numpy(),
        np.arange(1, 101)
    )

    y_true = rul["RUL"].to_numpy()

    # Verification supplementaire avec les sequences
    sequences_dir = DATA_DIR / "sequences"

    ids_path = sequences_dir / "test_engine_ids.npy"
    labels_path = sequences_dir / "y_test.npy"

    if ids_path.exists() and labels_path.exists():

        np.testing.assert_array_equal(
            np.load(ids_path).reshape(-1),
            last_cycles["engine_id"].to_numpy()
        )

        np.testing.assert_allclose(
            np.load(labels_path).reshape(-1),
            y_true
        )

        print("Alignement des moteurs et RUL : OK")

    models = {
        "Baseline": "baseline.joblib",
        "RF initial": "random_forest.joblib",
        "RF optimise": "random_forest_optimized.joblib"
    }

    results = []

    predictions_table = last_cycles[
        ["engine_id", "cycle"]
    ].copy()

    predictions_table["RUL_real"] = y_true

    for name, filename in models.items():

        print(f"\nEvaluation : {name}")

        model = joblib.load(MODELS_DIR / filename)

        features = list(model.feature_names_in_)

        X_test = last_cycles[features]

        start = time.perf_counter()

        predictions = np.maximum(
            model.predict(X_test), 0
        )

        duration = time.perf_counter() - start

        assert np.isfinite(predictions).all()

        metrics = {
            "Model": name,
            "Observations": len(y_true),
            "MAE": float(
                mean_absolute_error(y_true, predictions)
            ),
            "RMSE": float(
                np.sqrt(
                    mean_squared_error(y_true, predictions)
                )
            ),
            "R2": float(
                r2_score(y_true, predictions)
            ),
            "NASA_Score": nasa_score(
                y_true, predictions
            ),
            "prediction_time": duration
        }

        results.append(metrics)

        column = name.replace(" ", "_")

        predictions_table[column] = predictions

        print("MAE :", metrics["MAE"])
        print("RMSE :", metrics["RMSE"])
        print("R2 :", metrics["R2"])
        print("NASA Score :", metrics["NASA_Score"])

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        DOCS_DIR / "final_models_comparison.csv",
        index=False
    )

    predictions_table.to_csv(
        DATA_DIR / "final_test_predictions.csv",
        index=False
    )

    report = {
        "responsable": "Safae Assal",
        "dataset": "NASA C-MAPSS FD001",
        "split": "test",
        "engines": 100,
        "models": results
    }

    with open(
        DOCS_DIR / "final_evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n===== COMPARAISON FINALE =====")
    print(comparison.to_string(index=False))

    print("\n===== APERCU DES PREDICTIONS =====")
    print(predictions_table.head(10).to_string(index=False))

    print("\nFichiers generes :")
    print("- final_models_comparison.csv")
    print("- final_evaluation_metrics.json")
    print("- final_test_predictions.csv")

    print("\nEVALUATION FINALE TERMINEE AVEC SUCCES")


if __name__ == "__main__":
    evaluate_models()
