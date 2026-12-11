
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR / "src"))

from maintenance_alerts import get_maintenance_alert
from train_baseline import nasa_score

DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"

MODEL_FILES = [
    ("Baseline", "baseline.joblib"),
    ("RF_initial", "random_forest.joblib"),
    ("RF_optimise", "random_forest_optimized.joblib")
]


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(
        DATA_DIR / "final_test_predictions.csv"
    )


@pytest.fixture(scope="module")
def metrics():
    return pd.read_csv(
        DOCS_DIR / "final_models_comparison.csv"
    )


@pytest.fixture(scope="module")
def last_cycles():

    test = pd.read_csv(
        DATA_DIR / "test_scaled.csv"
    )

    return (
        test.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )


# Tests des niveaux d'alerte

@pytest.mark.parametrize(
    "rul,expected",
    [
        (0, "CRITIQUE"),
        (19.99, "CRITIQUE"),
        (20, "ATTENTION"),
        (35, "ATTENTION"),
        (50, "ATTENTION"),
        (50.01, "NORMAL")
    ]
)
def test_alert_levels(rul, expected):

    status, recommendation = get_maintenance_alert(rul)

    assert status == expected
    assert len(recommendation) > 0


# Tests des valeurs invalides

@pytest.mark.parametrize(
    "rul",
    [-1, np.nan, np.inf, -np.inf]
)
def test_invalid_rul(rul):

    with pytest.raises(ValueError):
        get_maintenance_alert(rul)


# Verification des 100 moteurs

def test_final_dataset(predictions, last_cycles):

    rul = pd.read_csv(
        DATA_DIR / "rul_test.csv"
    )

    assert len(predictions) == 100
    assert predictions["engine_id"].nunique() == 100

    np.testing.assert_array_equal(
        predictions["engine_id"],
        np.arange(1, 101)
    )

    np.testing.assert_array_equal(
        predictions["cycle"],
        last_cycles["cycle"]
    )

    np.testing.assert_allclose(
        predictions["RUL_real"],
        rul["RUL"]
    )


# Verification des metriques finales

@pytest.mark.parametrize(
    "column,model_name",
    [
        ("Baseline", "Baseline"),
        ("RF_initial", "RF initial"),
        ("RF_optimise", "RF optimise")
    ]
)
def test_final_metrics(
    predictions, metrics, column, model_name
):

    actual = predictions["RUL_real"]
    predicted = predictions[column]

    row = metrics[
        metrics["Model"] == model_name
    ].iloc[0]

    assert row["Observations"] == 100

    assert np.isfinite(predicted).all()
    assert (predicted >= 0).all()

    assert mean_absolute_error(
        actual, predicted
    ) == pytest.approx(row["MAE"])

    assert np.sqrt(mean_squared_error(
        actual, predicted
    )) == pytest.approx(row["RMSE"])

    assert r2_score(
        actual, predicted
    ) == pytest.approx(row["R2"])

    assert nasa_score(
        actual, predicted
    ) == pytest.approx(row["NASA_Score"])


# Verification des predictions des modeles

@pytest.mark.parametrize(
    "column,filename",
    MODEL_FILES
)
def test_live_predictions(
    predictions, last_cycles, column, filename
):

    model = joblib.load(
        MODELS_DIR / filename
    )

    features = list(model.feature_names_in_)

    assert len(features) == 77

    actual_predictions = np.maximum(
        model.predict(last_cycles[features]),
        0
    )

    np.testing.assert_allclose(
        actual_predictions,
        predictions[column],
        rtol=1e-6,
        atol=1e-6
    )


# Verification des graphiques

def test_final_figures():

    figures = [
        "final_errors_comparison.png",
        "final_nasa_comparison.png",
        "final_rul_predictions.png",
        "final_errors_distribution.png",
        "final_real_vs_predicted.png"
    ]

    for filename in figures:

        path = DOCS_DIR / "figures" / filename

        assert path.exists()
        assert path.stat().st_size > 0


# Test du lancement du dashboard

def test_dashboard_start():

    app = AppTest.from_file(
        str(ROOT_DIR / "dashboard" / "app.py"),
        default_timeout=120
    ).run()

    assert len(app.exception) == 0
    assert len(app.error) == 0

    assert app.sidebar.selectbox[0].value == 1
    assert app.sidebar.selectbox[1].value == "Baseline"

    values = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert values["Moteurs disponibles"] == "100"
    assert values["Configurations ML"] == "3"
    assert values["Variables du modele"] == "77"

    assert values["RUL predite"] == "173.05 cycles"


# Test interactif du dashboard

def test_dashboard_selection():

    app = AppTest.from_file(
        str(ROOT_DIR / "dashboard" / "app.py"),
        default_timeout=120
    ).run()

    app.sidebar.selectbox[0].set_value(3)

    app.sidebar.selectbox[1].set_value(
        "RF optimise"
    )

    app.run()

    assert len(app.exception) == 0
    assert len(app.error) == 0

    values = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert values["Dernier cycle"] == "126"
    assert values["RUL predite"] == "51.77 cycles"
    assert values["RUL reelle"] == "69 cycles"
    assert values["Erreur absolue"] == "17.23 cycles"

    assert any(
        "NORMAL" in element.value
        for element in app.success
    )
