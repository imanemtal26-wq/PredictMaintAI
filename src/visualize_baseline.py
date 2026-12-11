
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA_DIR / "baseline_validation.csv"
)

# Graphique 1 : RUL reelle vs RUL predite

plt.figure(figsize=(8, 6))

plt.scatter(
    df["RUL"],
    df["RUL_predicted"],
    alpha=0.35,
    color="royalblue"
)

maximum = max(
    df["RUL"].max(),
    df["RUL_predicted"].max()
)

plt.plot(
    [0, maximum],
    [0, maximum],
    "r--",
    label="Prediction parfaite"
)

plt.xlabel("RUL reelle (cycles)")
plt.ylabel("RUL predite (cycles)")
plt.title("Baseline - RUL reelle vs predite")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_real_vs_predicted.png",
    dpi=150
)

plt.close()

# Graphique 2 : Distribution des erreurs

errors = df["RUL_predicted"] - df["RUL"]

plt.figure(figsize=(8, 5))

plt.hist(
    errors,
    bins=40,
    color="steelblue",
    edgecolor="white"
)

plt.axvline(0, color="red", linestyle="--")

plt.xlabel("Erreur de prediction (cycles)")
plt.ylabel("Frequence")
plt.title("Baseline - Distribution des erreurs")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_errors.png",
    dpi=150
)

plt.close()

# Graphique 3 : Evolution de la RUL par moteur

engine_id = df["engine_id"].iloc[0]

engine = df[
    df["engine_id"] == engine_id
].sort_values("cycle")

plt.figure(figsize=(10, 5))

plt.plot(
    engine["cycle"],
    engine["RUL"],
    label="RUL reelle",
    linewidth=2
)

plt.plot(
    engine["cycle"],
    engine["RUL_predicted"],
    label="RUL predite",
    linestyle="--"
)

plt.xlabel("Cycle")
plt.ylabel("RUL (cycles)")
plt.title(f"Baseline - Moteur {engine_id}")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_engine_prediction.png",
    dpi=150
)

plt.close()

print("===== VISUALISATION BASELINE =====")
print("Responsable : Safae Assal")
print("Moteur selectionne :", engine_id)
print("Graphiques generes :")
print("- baseline_real_vs_predicted.png")
print("- baseline_errors.png")
print("- baseline_engine_prediction.png")
print("VISUALISATION TERMINEE AVEC SUCCES")
