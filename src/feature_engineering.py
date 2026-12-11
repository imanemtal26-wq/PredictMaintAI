
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"


def create_features(df):

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True).copy()

    sensors = [
        col for col in df.columns
        if col.startswith("sensor_")
    ]

    features = {}

    for sensor in sensors:

        grouped = df.groupby("engine_id")[sensor]

        # Moyenne mobile sur 5 cycles
        features[f"{sensor}_mean_5"] = grouped.transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )

        # Moyenne mobile sur 10 cycles
        features[f"{sensor}_mean_10"] = grouped.transform(
            lambda x: x.rolling(10, min_periods=1).mean()
        )

        # Ecart-type mobile
        features[f"{sensor}_std_5"] = grouped.transform(
            lambda x: x.rolling(
                5, min_periods=1
            ).std(ddof=0)
        )

        # Variation entre deux cycles
        features[f"{sensor}_diff"] = grouped.diff().fillna(0)

    df = pd.concat(
        [df, pd.DataFrame(features, index=df.index)],
        axis=1
    )

    return df


if __name__ == "__main__":

    train = pd.read_csv(DATA_DIR / "train_clean.csv")
    test = pd.read_csv(DATA_DIR / "test_clean.csv")

    train_features = create_features(train)
    test_features = create_features(test)

    train_features.to_csv(
        DATA_DIR / "train_features.csv", index=False
    )

    test_features.to_csv(
        DATA_DIR / "test_features.csv", index=False
    )

    print("===== FEATURE ENGINEERING =====")
    print("Responsable : Imane Mtal")
    print("Train avant :", train.shape)
    print("Train apres :", train_features.shape)
    print("Test avant :", test.shape)
    print("Test apres :", test_features.shape)
    print("Variables ajoutees :",
          train_features.shape[1] - train.shape[1])
    print("Valeurs manquantes Train :",
          train_features.isnull().sum().sum())
    print("Valeurs manquantes Test :",
          test_features.isnull().sum().sum())
    print("FEATURE ENGINEERING TERMINE")
