
from pathlib import Path
import subprocess
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"


def run_step(number, title, arguments):

    print("\n" + "=" * 65, flush=True)
    print(f"ETAPE {number} : {title}", flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT_DIR,
        check=True
    )

    duration = time.perf_counter() - start

    print(
        f"\nETAPE {number} REUSSIE : "
        f"{duration:.2f} secondes",
        flush=True
    )

    return duration


def main():

    print("=" * 65)
    print("PREDICTMAINTAI - PIPELINE MACHINE LEARNING")
    print("Responsable : Safae Assal")
    print("PFA B11 - EMSI")
    print("=" * 65, flush=True)

    # Verification des donnees preparees par Imane

    required_files = [
        "train_scaled.csv",
        "validation_scaled.csv",
        "test_scaled.csv",
        "rul_test.csv"
    ]

    missing = [
        filename
        for filename in required_files
        if not (DATA_DIR / filename).exists()
    ]

    if missing:

        print("\nFichiers manquants :")

        for filename in missing:
            print("-", filename)

        print("\nExecuter le pipeline Data avant le pipeline ML.")

        sys.exit(1)

    print("\nDonnees Data disponibles : OK", flush=True)

    steps = [
        (
            "Entrainement de la baseline",
            ["src/train_baseline.py"]
        ),
        (
            "Visualisation de la baseline",
            ["src/visualize_baseline.py"]
        ),
        (
            "Entrainement Random Forest",
            ["src/train_random_forest.py"]
        ),
        (
            "Optimisation Random Forest",
            ["src/optimize_random_forest.py"]
        ),
        (
            "Comparaison des modeles",
            ["src/visualize_models.py"]
        ),
        (
            "Evaluation finale des 100 moteurs",
            ["src/evaluate_models.py"]
        ),
        (
            "Visualisation finale",
            ["src/visualize_final_results.py"]
        ),
        (
            "Tests automatises du projet",
            ["-m", "pytest", "tests/", "-q"]
        )
    ]

    start = time.perf_counter()

    durations = []

    for number, (title, arguments) in enumerate(steps, 1):

        try:

            duration = run_step(
                number,
                title,
                arguments
            )

            durations.append((title, duration))

        except subprocess.CalledProcessError as error:

            print(
                f"\nECHEC DE L'ETAPE {number} : {title}"
            )

            sys.exit(error.returncode)

    total = time.perf_counter() - start

    print("\n" + "=" * 65)
    print("BILAN DU PIPELINE MACHINE LEARNING")
    print("=" * 65)

    for title, duration in durations:

        print(f"{title} : {duration:.2f} s")

    print(f"\nEtapes reussies : {len(durations)}/{len(steps)}")
    print(f"Temps total : {total:.2f} secondes")

    print("\nModeles disponibles :")
    print("- baseline.joblib")
    print("- random_forest.joblib")
    print("- random_forest_optimized.joblib")

    print("\nDashboard disponible avec :")
    print("python -m streamlit run dashboard/app.py")

    print("\nPIPELINE ML TERMINE AVEC SUCCES")


if __name__ == "__main__":
    main()
