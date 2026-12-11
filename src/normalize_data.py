
from pathlib import Path
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA_DIR / "train_features.csv")
test = pd.read_csv(DATA_DIR / "test_features.csv")

# Separation par moteur : 80% train, 20% validation
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(train, groups=train["engine_id"])
)

train_set = train.iloc[train_idx].copy()
val_set = train.iloc[val_idx].copy()
test_set = test.copy()

# Colonnes a normaliser
features = [
    col for col in train.columns
    if col not in ["engine_id", "cycle", "RUL"]
]

# Normalisation sans fuite de donnees
scaler = StandardScaler()

train_set[features] = scaler.fit_transform(
    train_set[features]
)

val_set[features] = scaler.transform(
    val_set[features]
)

test_set[features] = scaler.transform(
    test_set[features]
)

# Verification de la separation des moteurs
assert set(train_set["engine_id"]).isdisjoint(
    set(val_set["engine_id"])
)

# Sauvegarde des fichiers
train_set.to_csv(
    DATA_DIR / "train_scaled.csv", index=False
)

val_set.to_csv(
    DATA_DIR / "validation_scaled.csv", index=False
)

test_set.to_csv(
    DATA_DIR / "test_scaled.csv", index=False
)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

print("===== NORMALISATION DES DONNEES =====")
print("Responsable : Imane Mtal")
print("Train :", train_set.shape)
print("Validation :", val_set.shape)
print("Test :", test_set.shape)
print("Moteurs Train :", train_set["engine_id"].nunique())
print("Moteurs Validation :", val_set["engine_id"].nunique())
print("Moteurs Test :", test_set["engine_id"].nunique())
print("Variables normalisees :", len(features))
print("Separation des moteurs : OK")
print("NORMALISATION TERMINEE")
