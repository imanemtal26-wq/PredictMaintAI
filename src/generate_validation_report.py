
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
SEQ_DIR = DATA_DIR / "sequences"
DOCS_DIR = ROOT_DIR / "docs"

DOCS_DIR.mkdir(parents=True, exist_ok=True)

report = {
    "project": "PredictMaintAI",
    "responsable": "Imane Mtal",
    "dataset": "NASA C-MAPSS FD001",
    "seance": 6,
    "date": datetime.now().isoformat(),
    "datasets": {},
    "sequences": {}
}

for name, filename in [
    ("train", "train_scaled.csv"),
    ("validation", "validation_scaled.csv"),
    ("test", "test_scaled.csv")
]:

    df = pd.read_csv(DATA_DIR / filename)

    report["datasets"][name] = {
        "rows": len(df),
        "columns": len(df.columns),
        "engines": int(df["engine_id"].nunique()),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_cycles": int(
            df.duplicated(["engine_id", "cycle"]).sum()
        )
    }

for split in ["train", "val", "test"]:

    X = np.load(SEQ_DIR / f"X_{split}.npy")
    y = np.load(SEQ_DIR / f"y_{split}.npy")

    report["sequences"][split] = {
        "X_shape": list(X.shape),
        "y_shape": list(y.shape),
        "window_size": int(X.shape[1]),
        "features": int(X.shape[2]),
        "invalid_values": int(
            (~np.isfinite(X)).sum()
            + (~np.isfinite(y)).sum()
        ),
        "labels_aligned": bool(len(X) == len(y)),
        "negative_rul": int((y < 0).sum())
    }

train = pd.read_csv(DATA_DIR / "train_scaled.csv")
val = pd.read_csv(DATA_DIR / "validation_scaled.csv")

report["engine_separation"] = set(
    train["engine_id"]
).isdisjoint(set(val["engine_id"]))

valid = (
    report["engine_separation"]
    and all(
        d["missing_values"] == 0
        and d["duplicate_cycles"] == 0
        for d in report["datasets"].values()
    )
    and all(
        s["invalid_values"] == 0
        and s["labels_aligned"]
        and s["negative_rul"] == 0
        and s["window_size"] == 30
        for s in report["sequences"].values()
    )
)

report["status"] = "VALIDATED" if valid else "FAILED"

path = DOCS_DIR / "data_validation_report.json"

with open(path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("===== RAPPORT DE VALIDATION DATA =====")
print(json.dumps(report, indent=4))
print("Rapport sauvegarde :", path)
print("Statut :", report["status"])

raise SystemExit(0 if valid else 1)
