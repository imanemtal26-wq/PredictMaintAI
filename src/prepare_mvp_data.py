from pathlib import Path
import subprocess
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[1]

STEPS = [
    ("Pipeline Data", "data_pipeline.py"),
    ("Sequences LSTM", "create_sequences.py")
]

def prepare_mvp():

    start = time.time()

    print("===== PREDICTMAINTAI - MVP DATA =====")
    print("Responsable : Imane Mtal")

    for name, script in STEPS:

        print(f"\nExecution : {name}", flush=True)

        result = subprocess.run(
            [sys.executable, str(ROOT_DIR / "src" / script)],
            cwd=ROOT_DIR
        )

        if result.returncode != 0:
            print(f"ERREUR : {name}")
            return False

        print(f"OK : {name}")

    print("\n===== VALIDATION AUTOMATISEE =====")

    result = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "tests/test_preprocessing.py",
            "tests/test_data_pipeline.py",
            "tests/test_sequences.py",
            "-v"
        ],
        cwd=ROOT_DIR
    )

    if result.returncode != 0:
        print("ERREUR : Tests non valides")
        return False

    print("\n===== MVP DATA VALIDE =====")
    print("Pipeline Data : OK")
    print("Sequences LSTM : OK")
    print("Tests automatises : OK")
    print("Donnees pretes pour les modeles")
    print(f"Duree : {time.time() - start:.2f} secondes")

    return True

if __name__ == "__main__":
    sys.exit(0 if prepare_mvp() else 1)
