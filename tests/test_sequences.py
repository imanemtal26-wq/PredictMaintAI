
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
SEQ_DIR = DATA_DIR / "sequences"

sys.path.insert(0, str(ROOT_DIR / "src"))

from create_sequences import (
    create_sequences,
    create_test_sequences
)


@pytest.fixture(scope="module")
def sequences():
    return {
        name: np.load(SEQ_DIR / f"{name}.npy")
        for name in [
            "X_train", "y_train",
            "X_val", "y_val",
            "X_test", "y_test"
        ]
    }


def test_files_exist():
    files = [
        "X_train.npy", "y_train.npy",
        "X_val.npy", "y_val.npy",
        "X_test.npy", "y_test.npy",
        "test_engine_ids.npy",
        "feature_names.csv"
    ]

    for filename in files:
        assert (SEQ_DIR / filename).is_file()


def test_dimensions(sequences):
    for name in ["X_train", "X_val", "X_test"]:
        assert sequences[name].ndim == 3
        assert len(sequences[name]) > 0


def test_window_size(sequences):
    for name in ["X_train", "X_val", "X_test"]:
        assert sequences[name].shape[1] == 30


def test_labels_alignment(sequences):
    for split in ["train", "val", "test"]:
        assert len(sequences[f"X_{split}"]) == len(
            sequences[f"y_{split}"]
        )


def test_no_invalid_values(sequences):
    for array in sequences.values():
        assert np.isfinite(array).all()


def test_positive_rul(sequences):
    for name in ["y_train", "y_val", "y_test"]:
        assert (sequences[name] >= 0).all()


def test_features_consistency(sequences):
    features = pd.read_csv(
        SEQ_DIR / "feature_names.csv"
    )

    for name in ["X_train", "X_val", "X_test"]:
        assert sequences[name].shape[2] == len(features)


def test_test_engine_count(sequences):
    assert sequences["X_test"].shape[0] == 100

    ids = np.load(SEQ_DIR / "test_engine_ids.npy")
    assert np.array_equal(ids, np.arange(1, 101))


def test_rul_alignment(sequences):
    expected = pd.read_csv(
        DATA_DIR / "rul_test.csv"
    )["RUL"].to_numpy()

    np.testing.assert_allclose(
        sequences["y_test"], expected
    )


def test_sequence_no_engine_mixing():
    df = pd.DataFrame({
        "engine_id": [1, 1, 1, 2, 2, 2],
        "cycle": [1, 2, 3, 1, 2, 3],
        "sensor_1": [10, 11, 12, 20, 21, 22],
        "RUL": [2, 1, 0, 2, 1, 0]
    })

    X, y = create_sequences(
        df, ["sensor_1"], window_size=3
    )

    assert X.shape == (2, 3, 1)

    np.testing.assert_array_equal(
        X[0, :, 0], [10, 11, 12]
    )

    np.testing.assert_array_equal(
        X[1, :, 0], [20, 21, 22]
    )

    np.testing.assert_array_equal(y, [0, 0])


def test_short_test_sequence():
    df = pd.DataFrame({
        "engine_id": [1, 1],
        "cycle": [1, 2],
        "sensor_1": [10, 11]
    })

    X, ids = create_test_sequences(
        df, ["sensor_1"], window_size=3
    )

    assert X.shape == (1, 3, 1)

    np.testing.assert_array_equal(
        X[0, :, 0], [10, 10, 11]
    )
