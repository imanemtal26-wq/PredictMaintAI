
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "docs"
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = DOCS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("===== COMPARAISON DES MODELES =====")
print("Responsable : Safae Assal")

files = {
    "Baseline": "baseline_metrics.json",
    "RF initial": "random_forest_metrics.json",
    "RF optimise": "random_forest_optimized_metrics.json"
}

results = []

for name, filename in files.items():

    with open(
        DOCS_DIR / filename,
        encoding="utf-8"
    ) as file:
        metrics = json.load(file)

    results.append({
        "Model": name,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "NASA_Score": metrics["NASA_Score"]
    })

df = pd.DataFrame(results)

df.to_csv(
    DOCS_DIR / "models_comparison.csv",
    index=False
)

print(df.to_string(index=False))

colors = ["steelblue", "orange", "seagreen"]

# Graphique 1 : Comparaison MAE et RMSE

df.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(9, 6),
    color=["steelblue", "seagreen"]
)

plt.ylabel("Erreur (cycles)")
plt.title("Comparaison des performances ML")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "models_errors_comparison.png",
    dpi=150
)

plt.close()

# Graphique 2 : Comparaison NASA Score

plt.figure(figsize=(9, 6))

bars = plt.bar(
    df["Model"],
    df["NASA_Score"],
    color=colors
)

plt.bar_label(bars, fmt="%.0f", padding=4)
plt.ylabel("NASA Score")
plt.title("Comparaison du NASA Score")
plt.ylim(0, df["NASA_Score"].max() * 1.15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "models_nasa_comparison.png",
    dpi=150
)

plt.close()

# Chargement du Random Forest optimise

model = joblib.load(
    MODELS_DIR / "random_forest_optimized.joblib"
)

features = list(model.feature_names_in_)

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    DOCS_DIR / "random_forest_optimized_importance.csv",
    index=False
)

# Graphique 3 : Importance des variables

top10 = importance.head(10).sort_values("importance")

plt.figure(figsize=(10, 6))

plt.barh(
    top10["feature"],
    top10["importance"],
    color="seagreen"
)

plt.xlabel("Importance")
plt.title("Random Forest optimise - Top 10 variables")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "rf_optimized_importance.png",
    dpi=150
)

plt.close()

# Export des predictions du modele optimise

val = pd.read_csv(
    DATA_DIR / "validation_scaled.csv"
)

val = val[val["cycle"] >= 30].copy()

predictions = np.maximum(
    model.predict(val[features]),
    0
)

output = val[["engine_id", "cycle", "RUL"]].copy()
output["RUL_predicted"] = predictions

output.to_csv(
    DATA_DIR / "random_forest_optimized_validation.csv",
    index=False
)

print("\nGraphiques generes :")
print("- models_errors_comparison.png")
print("- models_nasa_comparison.png")
print("- rf_optimized_importance.png")

print("\nRapport : models_comparison.csv")
print("Predictions optimisees :", len(output))
print("VISUALISATION TERMINEE AVEC SUCCES")
