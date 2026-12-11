
from pathlib import Path
import pandas as pd

# Chemin vers les donnees
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"

# Noms des 26 colonnes
COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_data():
    train = pd.read_csv(
        DATA_DIR / "train_FD001.txt",
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    test = pd.read_csv(
        DATA_DIR / "test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    rul = pd.read_csv(
        DATA_DIR / "RUL_FD001.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    return train, test, rul


if __name__ == "__main__":
    train, test, rul = load_data()

    print("===== PREDICTMAINT AI =====")
    print("Chargement des donnees NASA FD001")
    print("Responsable : Imane Mtal")

    print("\n===== DIMENSIONS =====")
    print("Train :", train.shape)
    print("Test :", test.shape)
    print("RUL :", rul.shape)

    print("\n===== NOMBRE DE MOTEURS =====")
    print("Train :", train["engine_id"].nunique())
    print("Test :", test["engine_id"].nunique())

    print("\n===== APERCU DES DONNEES =====")
    print(train.head().to_string())

    print("\n===== COLONNES =====")
    print(train.columns.tolist())

    print("\nCHARGEMENT TERMINE AVEC SUCCES")
