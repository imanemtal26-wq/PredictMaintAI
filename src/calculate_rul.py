from pathlib import Path
from load_data import load_data

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "data" / "processed"


def calculate_rul(train):
    train = train.copy()
    max_cycles = train.groupby("engine_id")["cycle"].transform("max")
    train["RUL"] = max_cycles - train["cycle"]
    return train


if __name__ == "__main__":
    train, test, rul = load_data()
    train = calculate_rul(train)

    print("===== CALCUL DE LA RUL =====")
    print("Responsable : Imane Mtal")
    print("Dimensions :", train.shape)
    print(train[["engine_id", "cycle", "RUL"]].head(10))

    assert (train["RUL"] >= 0).all()

    last_cycles = train.groupby("engine_id")["cycle"].idxmax()
    assert (train.loc[last_cycles, "RUL"] == 0).all()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train_with_rul.csv", index=False)

    print("RUL positive ou nulle : OK")
    print("RUL finale de chaque moteur : OK")
    print("CALCUL DE LA RUL TERMINE")
