
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

sys.path.insert(0, str(ROOT_DIR / "src"))

from train_baseline import nasa_score


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(
        DATA_DIR / "baseline_validation.csv"
    )


@pytest.fixture(scope="module")
def metrics():
    with open(
        DOCS_DIR / "baseline_metrics.json",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def test_model_exists():
    assert (MODELS_DIR / "baseline.joblib").is_file()


def test_model_loading():
    model = joblib.load(
        MODELS_DIR / "baseline.joblib"
    )
    assert hasattr(model, "predict")


def test_prediction_count(predictions):
    assert len(predictions) == 3490


def test_positive_predictions(predictions):
    assert (predictions["RUL_predicted"] >= 0).all()


def test_no_invalid_predictions(predictions):
    assert np.isfinite(
        predictions["RUL_predicted"]
    ).all()


def test_rmse(metrics, predictions):
    errors = (
        predictions["RUL_predicted"]
        - predictions["RUL"]
    )

    expected = np.sqrt(np.mean(errors ** 2))

    assert np.isclose(metrics["RMSE"], expected)


def test_mae(metrics, predictions):
    expected = np.mean(
        np.abs(
            predictions["RUL_predicted"]
            - predictions["RUL"]
        )
    )

    assert np.isclose(metrics["MAE"], expected)


def test_nasa_perfect_prediction():
    assert nasa_score([50, 100], [50, 100]) == 0


def test_nasa_asymmetric_penalty():
    underestimate = nasa_score([100], [90])
    overestimate = nasa_score([100], [110])

    assert overestimate > underestimate


def test_nasa_score(metrics, predictions):
    expected = nasa_score(
        predictions["RUL"],
        predictions["RUL_predicted"]
    )

    assert np.isclose(
        metrics["NASA_Score"], expected
    )


def test_model_prediction():
    model = joblib.load(
        MODELS_DIR / "baseline.joblib"
    )

    val = pd.read_csv(
        DATA_DIR / "validation_scaled.csv"
    )

    features = list(model.feature_names_in_)

    X = val[features].head(10)

    result = model.predict(X)

    assert result.shape == (10,)
    assert np.isfinite(result).all()


def test_figures_exist():
    for filename in [
        "baseline_real_vs_predicted.png",
        "baseline_errors.png",
        "baseline_engine_prediction.png"
    ]:
        path = DOCS_DIR / "figures" / filename
        assert path.is_file()
        assert path.stat().st_size > 0
