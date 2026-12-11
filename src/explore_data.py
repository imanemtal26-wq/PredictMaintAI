
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "docs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train, test, rul = load_data()

print("===== ANALYSE EXPLORATOIRE =====")
print("Responsable : Imane Mtal")

# 1. Informations generales
print("\n===== INFORMATIONS =====")
train.info()

# 2. Statistiques descriptives
print("\n===== STATISTIQUES =====")
print(train.describe().T)

# 3. Valeurs manquantes
print("\n===== VALEURS MANQUANTES =====")
print("Train :", train.isnull().sum().sum())
print("Test :", test.isnull().sum().sum())
print("RUL :", rul.isnull().sum().sum())

# 4. Doublons
print("\n===== DOUBLONS =====")
print("Train :", train.duplicated().sum())
print("Test :", test.duplicated().sum())

# 5. Colonnes constantes
constant_columns = [
    col for col in train.columns
    if train[col].nunique() <= 1
]

print("\n===== COLONNES CONSTANTES =====")
print(constant_columns)

# 6. Duree de fonctionnement des moteurs
engine_lifetime = train.groupby("engine_id")["cycle"].max()

print("\n===== DUREE DE FONCTIONNEMENT =====")
print(engine_lifetime.describe())

plt.figure(figsize=(10, 6))
sns.histplot(engine_lifetime, bins=20, kde=True)
plt.title("Distribution de la duree de vie des moteurs")
plt.xlabel("Nombre de cycles")
plt.ylabel("Nombre de moteurs")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "distribution_cycles.png", dpi=150)
plt.close()

# 7. Evolution des capteurs du moteur 1
engine = train[train["engine_id"] == 1]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, sensor in zip(
    axes.flatten(),
    ["sensor_2", "sensor_3", "sensor_4", "sensor_7"]
):
    ax.plot(engine["cycle"], engine[sensor])
    ax.set_title(sensor)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Mesure du capteur")

fig.suptitle("Evolution des capteurs - Moteur 1")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "evolution_capteurs.png", dpi=150)
plt.close()

# 8. Matrice de correlation
sensors = [
    col for col in train.columns
    if col.startswith("sensor_")
    and train[col].nunique() > 1
]

plt.figure(figsize=(13, 10))
sns.heatmap(
    train[sensors].corr(),
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)
plt.title("Matrice de correlation des capteurs")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_capteurs.png", dpi=150)
plt.close()

print("\n===== GRAPHIQUES GENERES =====")
print("distribution_cycles.png")
print("evolution_capteurs.png")
print("correlation_capteurs.png")

print("\nANALYSE EXPLORATOIRE TERMINEE")
