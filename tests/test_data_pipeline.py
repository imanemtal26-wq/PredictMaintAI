
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
import joblib

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"


@pytest.fixture(scope="module")
def datasets():
    train = pd.read_csv(DATA_DIR / "train_scaled.csv")
    val = pd.read_csv(DATA_DIR / "validation_scaled.csv")
    test = pd.read_csv(DATA_DIR / "test_scaled.csv")
    return train, val, test


def test_files_exist():
    for filename in [
        "train_scaled.csv",
        "validation_scaled.csv",
        "test_scaled.csv"
    ]:
        assert (DATA_DIR / filename).is_file()


def test_no_missing_values(datasets):
    for df in datasets:
        assert df.isnull().sum().sum() == 0


def test_engine_separation(datasets):
    train, val, test = datasets

    assert set(train["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )


def test_engine_counts(datasets):
    train, val, test = datasets

    assert train["engine_id"].nunique() == 80
    assert val["engine_id"].nunique() == 20
    assert test["engine_id"].nunique() == 100


def test_rul_positive(datasets):
    train, val, _ = datasets

    assert (train["RUL"] >= 0).all()
    assert (val["RUL"] >= 0).all()


def test_features_consistency(datasets):
    train, val, test = datasets

    assert list(train.columns) == list(val.columns)

    assert [
        c for c in train.columns if c != "RUL"
    ] == list(test.columns)


def test_temporal_features(datasets):
    train, _, _ = datasets

    assert any(
        col.endswith("_mean_5")
        for col in train.columns
    )

    assert any(
        col.endswith("_std_5")
        for col in train.columns
    )


def test_normalization(datasets):
    train, _, _ = datasets

    features = [
        c for c in train.columns
        if c not in ["engine_id", "cycle", "RUL"]
    ]

    assert np.allclose(
        train[features].mean().values,
        0,
        atol=1e-6
    )


def test_scaler_exists():
    path = ROOT_DIR / "models" / "scaler.joblib"

    assert path.is_file()

    scaler = joblib.load(path)

    assert hasattr(scaler, "mean_")


def test_no_duplicate_cycles(datasets):
    for df in datasets:
        assert not df.duplicated(
            ["engine_id", "cycle"]
        ).any()
