
from pathlib import Path
import subprocess
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[1]

STEPS = [
    ("Chargement des donnees", "load_data.py"),
    ("Analyse exploratoire", "explore_data.py"),
    ("Calcul de la RUL", "calculate_rul.py"),
    ("Pretraitement", "preprocessing.py"),
    ("Feature Engineering", "feature_engineering.py"),
    ("Normalisation", "normalize_data.py")
]


def run_pipeline():

    start = time.time()

    print("=" * 50)
    print("PREDICTMAINTAI - PIPELINE DATA")
    print("Responsable : Imane Mtal")
    print("=" * 50)

    for index, (name, script) in enumerate(STEPS, 1):

        print(f"\nETAPE {index}/{len(STEPS)} : {name}")

        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "src" / script)],
            cwd=ROOT_DIR
        )

        if result.returncode != 0:
            print(f"ERREUR : {name}")
            return False

        print(f"OK : {name}")

    expected_files = [
        "train_scaled.csv",
        "validation_scaled.csv",
        "test_scaled.csv"
    ]

    for filename in expected_files:
        path = ROOT_DIR / "data" / "processed" / filename

        if not path.is_file() or path.stat().st_size == 0:
            print(f"Fichier manquant ou vide : {filename}")
            return False

    scaler = ROOT_DIR / "models" / "scaler.joblib"

    if not scaler.is_file() or scaler.stat().st_size == 0:
        print("Scaler manquant ou vide")
        return False

    duration = time.time() - start

    print("\n" + "=" * 50)
    print("PIPELINE DATA TERMINE AVEC SUCCES")
    print("Etapes executees : 6/6")
    print(f"Duree totale : {duration:.2f} secondes")
    print("Donnees disponibles pour le Machine Learning")
    print("=" * 50)

    return True


if __name__ == "__main__":
    sys.exit(0 if run_pipeline() else 1)
