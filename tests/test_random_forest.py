
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR / "src"))

from train_baseline import nasa_score

MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"
DATA_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = DOCS_DIR / "figures"


@pytest.fixture(scope="module")
def model():
    return joblib.load(
        MODELS_DIR / "random_forest_optimized.joblib"
    )


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(
        DATA_DIR / "random_forest_optimized_validation.csv"
    )


@pytest.fixture(scope="module")
def metrics():
    with open(
        DOCS_DIR / "random_forest_optimized_metrics.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


# Test 1
def test_initial_model_exists():
    assert (
        MODELS_DIR / "random_forest.joblib"
    ).exists()


# Test 2
def test_optimized_model_exists():
    assert (
        MODELS_DIR / "random_forest_optimized.joblib"
    ).exists()


# Test 3
def test_model_type(model):
    assert isinstance(model, RandomForestRegressor)


# Test 4
def test_number_features(model):
    assert model.n_features_in_ == 77


# Test 5
def test_predictions_count(predictions):
    assert len(predictions) == 3490


# Test 6
def test_predictions_positive(predictions):
    assert (
        predictions["RUL_predicted"] >= 0
    ).all()


# Test 7
def test_predictions_finite(predictions):
    assert np.isfinite(
        predictions["RUL_predicted"]
    ).all()


# Test 8
def test_mae(predictions, metrics):
    mae = mean_absolute_error(
        predictions["RUL"],
        predictions["RUL_predicted"]
    )

    assert mae == pytest.approx(metrics["MAE"])


# Test 9
def test_rmse(predictions, metrics):
    rmse = np.sqrt(mean_squared_error(
        predictions["RUL"],
        predictions["RUL_predicted"]
    ))

    assert rmse == pytest.approx(metrics["RMSE"])


# Test 10
def test_nasa_score(predictions, metrics):
    score = nasa_score(
        predictions["RUL"],
        predictions["RUL_predicted"]
    )

    assert score == pytest.approx(
        metrics["NASA_Score"]
    )


# Test 11
def test_optimization_improvement(metrics):
    with open(
        DOCS_DIR / "random_forest_metrics.json",
        encoding="utf-8"
    ) as file:
        initial = json.load(file)

    assert metrics["NASA_Score"] <= initial["NASA_Score"]


# Test 12
def test_feature_importance(model):
    assert len(model.feature_importances_) == 77

    assert np.sum(
        model.feature_importances_
    ) == pytest.approx(1.0)


# Test 13
def test_comparison_report():
    comparison = pd.read_csv(
        DOCS_DIR / "models_comparison.csv"
    )

    assert len(comparison) == 3

    assert set(comparison["Model"]) == {
        "Baseline",
        "RF initial",
        "RF optimise"
    }


# Test 14
def test_figures_exist():
    figures = [
        "models_errors_comparison.png",
        "models_nasa_comparison.png",
        "rf_optimized_importance.png"
    ]

    for figure in figures:
        path = FIGURES_DIR / figure

        assert path.exists()
        assert path.stat().st_size > 0


# Test 15
def test_model_prediction(model, predictions):
    val = pd.read_csv(
        DATA_DIR / "validation_scaled.csv"
    )

    val = val[val["cycle"] >= 30].copy()

    features = list(model.feature_names_in_)

    expected = np.maximum(
        model.predict(val[features]), 0
    )

    np.testing.assert_array_equal(
        val[["engine_id", "cycle"]].to_numpy(),
        predictions[["engine_id", "cycle"]].to_numpy()
    )

    np.testing.assert_allclose(
        expected,
        predictions["RUL_predicted"]
    )


# Test 16
def test_no_data_leakage():
    train = pd.read_csv(
        DATA_DIR / "train_scaled.csv"
    )

    val = pd.read_csv(
        DATA_DIR / "validation_scaled.csv"
    )

    assert set(train["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )
