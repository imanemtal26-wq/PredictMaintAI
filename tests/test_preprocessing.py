
import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from load_data import load_data
from calculate_rul import calculate_rul
from preprocessing import preprocess_data


def test_load_data():
    train, test, rul = load_data()

    assert train.shape == (20631, 26)
    assert test.shape == (13096, 26)
    assert rul.shape == (100, 1)


def test_engine_count():
    train, test, rul = load_data()

    assert train["engine_id"].nunique() == 100
    assert test["engine_id"].nunique() == 100


def test_rul_positive():
    train, _, _ = load_data()
    train = calculate_rul(train)

    assert (train["RUL"] >= 0).all()


def test_rul_final_cycle():
    train, _, _ = load_data()
    train = calculate_rul(train)

    last_cycles = train.groupby("engine_id")["cycle"].idxmax()

    assert (train.loc[last_cycles, "RUL"] == 0).all()


def test_no_missing_values():
    train, test, _ = load_data()
    train, test, _ = preprocess_data(train, test)

    assert train.isnull().sum().sum() == 0
    assert test.isnull().sum().sum() == 0


def test_no_duplicates():
    train, test, _ = load_data()
    train, test, _ = preprocess_data(train, test)

    assert train.duplicated(["engine_id", "cycle"]).sum() == 0
    assert test.duplicated(["engine_id", "cycle"]).sum() == 0


def test_constant_columns_removed():
    train, test, _ = load_data()
    train, test, removed = preprocess_data(train, test)

    assert len(removed) > 0

    for col in removed:
        assert col not in train.columns
        assert col not in test.columns


def test_data_consistency():
    train, test, _ = load_data()
    train, test, _ = preprocess_data(train, test)

    assert "RUL" in train.columns
    assert "RUL" not in test.columns
    assert train.drop(columns=["RUL"]).columns.tolist() == test.columns.tolist()
