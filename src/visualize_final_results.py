
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]

DOCS_DIR = ROOT_DIR / "docs"
DATA_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = DOCS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("===== VISUALISATION FINALE =====")
print("Responsable : Safae Assal")

metrics = pd.read_csv(
    DOCS_DIR / "final_models_comparison.csv"
)

predictions = pd.read_csv(
    DATA_DIR / "final_test_predictions.csv"
)

# Graphique 1 : Comparaison MAE et RMSE

metrics.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "seagreen"]
)

plt.title("Evaluation finale - 100 moteurs de test")
plt.ylabel("Erreur en cycles")
plt.xlabel("Modele")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "final_errors_comparison.png",
    dpi=150
)

plt.close()

# Graphique 2 : NASA Score

plt.figure(figsize=(10, 6))

bars = plt.bar(
    metrics["Model"],
    metrics["NASA_Score"],
    color=["steelblue", "orange", "seagreen"]
)

plt.bar_label(bars, fmt="%.0f", padding=4)
plt.yscale("log")
plt.title("NASA Score - Evaluation finale")
plt.ylabel("NASA Score (echelle logarithmique)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "final_nasa_comparison.png",
    dpi=150
)

plt.close()

# Graphique 3 : RUL reelle et predite

plt.figure(figsize=(15, 7))

plt.plot(
    predictions["engine_id"],
    predictions["RUL_real"],
    label="RUL reelle",
    color="black",
    linewidth=2
)

plt.plot(
    predictions["engine_id"],
    predictions["Baseline"],
    label="Baseline",
    color="steelblue",
    alpha=0.8
)

plt.plot(
    predictions["engine_id"],
    predictions["RF_optimise"],
    label="Random Forest optimise",
    color="seagreen",
    alpha=0.8
)

plt.xlabel("Identifiant du moteur")
plt.ylabel("RUL en cycles")
plt.title("RUL reelle et predite - 100 moteurs")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "final_rul_predictions.png",
    dpi=150
)

plt.close()

# Graphique 4 : Distribution des erreurs

plt.figure(figsize=(10, 6))

for column, label in [
    ("Baseline", "Baseline"),
    ("RF_initial", "RF initial"),
    ("RF_optimise", "RF optimise")
]:

    errors = (
        predictions[column]
        - predictions["RUL_real"]
    )

    plt.hist(
        errors,
        bins=20,
        alpha=0.45,
        label=label
    )

plt.axvline(0, color="black", linestyle="--")
plt.xlabel("Erreur de prediction en cycles")
plt.ylabel("Nombre de moteurs")
plt.title("Distribution des erreurs sur le jeu de test")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "final_errors_distribution.png",
    dpi=150
)

plt.close()

# Graphique 5 : RUL reelle vs predite

plt.figure(figsize=(9, 7))

for column, label in [
    ("Baseline", "Baseline"),
    ("RF_initial", "RF initial"),
    ("RF_optimise", "RF optimise")
]:

    plt.scatter(
        predictions["RUL_real"],
        predictions[column],
        alpha=0.5,
        label=label
    )

maximum = predictions[
    ["RUL_real", "Baseline",
     "RF_initial", "RF_optimise"]
].to_numpy().max()

plt.plot(
    [0, maximum],
    [0, maximum],
    "k--",
    label="Prediction parfaite"
)

plt.xlabel("RUL reelle")
plt.ylabel("RUL predite")
plt.title("Comparaison des predictions finales")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "final_real_vs_predicted.png",
    dpi=150
)

plt.close()

print("\n===== GRAPHIQUES GENERES =====")

for path in sorted(FIGURES_DIR.glob("final_*.png")):
    print(path.name)

print("\nNombre de moteurs :", len(predictions))
print("VISUALISATION FINALE TERMINEE AVEC SUCCES")
