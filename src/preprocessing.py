
from pathlib import Path
from load_data import load_data
from calculate_rul import calculate_rul

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "data" / "processed"


def preprocess_data(train, test):
    train = train.copy()
    test = test.copy()

    # Suppression des doublons
    train = train.drop_duplicates()
    test = test.drop_duplicates()

    # Verification des valeurs manquantes
    if train.isnull().any().any():
        raise ValueError("Valeurs manquantes dans train")

    if test.isnull().any().any():
        raise ValueError("Valeurs manquantes dans test")

    # Verification des identifiants et cycles
    for df in [train, test]:
        if df.duplicated(["engine_id", "cycle"]).any():
            raise ValueError("Cycles dupliques pour un moteur")

    # Identification des colonnes constantes
    constant_columns = [
        col for col in train.columns
        if col.startswith(("sensor_", "setting_"))
        and train[col].nunique() <= 1
    ]

    # Suppression des memes colonnes dans train et test
    train = train.drop(columns=constant_columns)
    test = test.drop(columns=constant_columns)

    # Tri chronologique
    train = train.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    test = test.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    # Calcul de la RUL pour l'entrainement uniquement
    train = calculate_rul(train)

    return train, test, constant_columns


if __name__ == "__main__":
    train, test, rul = load_data()

    print("===== PRETRAITEMENT DES DONNEES =====")
    print("Responsable : Imane Mtal")

    print("\n===== AVANT PRETRAITEMENT =====")
    print("Train :", train.shape)
    print("Test :", test.shape)

    train, test, removed = preprocess_data(train, test)

    print("\n===== COLONNES SUPPRIMEES =====")
    print(removed)
    print("Nombre :", len(removed))

    print("\n===== APRES PRETRAITEMENT =====")
    print("Train :", train.shape)
    print("Test :", test.shape)

    print("\n===== QUALITE DES DONNEES =====")
    print("Valeurs manquantes train :", train.isnull().sum().sum())
    print("Valeurs manquantes test :", test.isnull().sum().sum())
    print("Doublons train :", train.duplicated().sum())
    print("Doublons test :", test.duplicated().sum())
    print("RUL minimale :", train["RUL"].min())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        OUTPUT_DIR / "train_clean.csv",
        index=False
    )

    test.to_csv(
        OUTPUT_DIR / "test_clean.csv",
        index=False
    )

    rul.to_csv(
        OUTPUT_DIR / "rul_test.csv",
        index=False
    )

    print("\n===== FICHIERS GENERES =====")
    print("train_clean.csv")
    print("test_clean.csv")
    print("rul_test.csv")

    print("\nPRETRAITEMENT TERMINE AVEC SUCCES")
