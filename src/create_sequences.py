
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "sequences"

WINDOW_SIZE = 30

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_sequences(df, features, window_size=30):

    X = []
    y = []

    for engine_id, group in df.groupby("engine_id"):

        group = group.sort_values("cycle")

        values = group[features].to_numpy(
            dtype=np.float32
        )

        rul = group["RUL"].to_numpy(
            dtype=np.float32
        )

        for start in range(len(group) - window_size + 1):

            end = start + window_size

            X.append(values[start:end])
            y.append(rul[end - 1])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


def create_test_sequences(df, features, window_size=30):

    X = []
    engine_ids = []

    for engine_id, group in df.groupby("engine_id"):

        group = group.sort_values("cycle")

        values = group[features].to_numpy(
            dtype=np.float32
        )

        # Completer les moteurs ayant moins de 30 cycles
        if len(values) < window_size:

            values = np.pad(
                values,
                ((window_size - len(values), 0), (0, 0)),
                mode="edge"
            )

        X.append(values[-window_size:])
        engine_ids.append(engine_id)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(engine_ids)
    )


if __name__ == "__main__":

    train = pd.read_csv(DATA_DIR / "train_scaled.csv")
    val = pd.read_csv(DATA_DIR / "validation_scaled.csv")
    test = pd.read_csv(DATA_DIR / "test_scaled.csv")
    rul_test = pd.read_csv(DATA_DIR / "rul_test.csv")

    features = [
        col for col in train.columns
        if col not in ["engine_id", "cycle", "RUL"]
    ]

    X_train, y_train = create_sequences(
        train, features, WINDOW_SIZE
    )

    X_val, y_val = create_sequences(
        val, features, WINDOW_SIZE
    )

    X_test, engine_ids = create_test_sequences(
        test, features, WINDOW_SIZE
    )

    assert len(rul_test) == len(engine_ids)

    assert np.array_equal(
        engine_ids,
        np.arange(1, len(rul_test) + 1)
    )

    y_test = rul_test["RUL"].to_numpy(
        dtype=np.float32
    )

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)

    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    np.save(OUTPUT_DIR / "X_test.npy", X_test)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)

    np.save(
        OUTPUT_DIR / "test_engine_ids.npy",
        engine_ids
    )

    pd.DataFrame({"feature": features}).to_csv(
        OUTPUT_DIR / "feature_names.csv",
        index=False
    )

    print("===== SEQUENCES TEMPORELLES =====")
    print("Responsable : Imane Mtal")
    print("Taille de la fenetre :", WINDOW_SIZE)
    print("Nombre de variables :", len(features))
    print("X_train :", X_train.shape)
    print("y_train :", y_train.shape)
    print("X_val :", X_val.shape)
    print("y_val :", y_val.shape)
    print("X_test :", X_test.shape)
    print("y_test :", y_test.shape)
    print("Moteurs de test :", len(engine_ids))
    print("CREATION DES SEQUENCES TERMINEE")
