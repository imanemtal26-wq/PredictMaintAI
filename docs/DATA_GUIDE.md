
# PredictMaintAI - Guide technique Data

## Responsable
- Imane Mtal
- PFA B11
- EMSI - 2026/2027

## 1. Dataset

NASA C-MAPSS FD001.

Source :
https://zenodo.org/records/15346912

Fichiers nécessaires dans data/raw/ :

- train_FD001.txt
- test_FD001.txt
- RUL_FD001.txt

## 2. Installation

pip install -r requirements.txt

## 3. Execution du pipeline complet

python src/prepare_mvp_data.py

## 4. Modules disponibles

- load_data.py : chargement des donnees.
- explore_data.py : analyse exploratoire.
- calculate_rul.py : calcul de la RUL.
- preprocessing.py : nettoyage des donnees.
- feature_engineering.py : variables temporelles.
- normalize_data.py : separation et normalisation.
- data_pipeline.py : automatisation du pipeline.
- create_sequences.py : generation des sequences LSTM.
- prepare_mvp_data.py : integration et validation.
- generate_validation_report.py : rapport de qualite.

## 5. Separation des donnees

- Train : 80 moteurs.
- Validation : 20 moteurs.
- Test : 100 moteurs.

La separation est effectuee par moteur.
Le scaler est ajuste uniquement sur le Train.

## 6. Donnees pour les modeles classiques

Dossier data/processed/ :

- train_scaled.csv
- validation_scaled.csv
- test_scaled.csv
- rul_test.csv

Variable cible : RUL.

Exclure engine_id, cycle et RUL des variables
explicatives pour conserver la configuration actuelle.

## 7. Donnees pour le LSTM

Dossier data/processed/sequences/ :

- X_train.npy
- y_train.npy
- X_val.npy
- y_val.npy
- X_test.npy
- y_test.npy
- test_engine_ids.npy
- feature_names.csv

Format : nombre de sequences x 30 cycles x variables.

La cible RUL correspond au dernier cycle
de chaque fenetre temporelle.

## 8. Validation technique

- Pipeline Data : OK.
- Generation des sequences : OK.
- Tests automatises : OK.
- Duree totale du MVP Data : 92.35 secondes.

## 9. Rapport de qualite

python src/generate_validation_report.py

Rapport genere :
docs/data_validation_report.json

## 10. Recommandations

- Utiliser Train pour entrainer les modeles.
- Utiliser Validation pour choisir les hyperparametres.
- Reserver Test pour l'evaluation finale.
- Ne pas ajuster le scaler sur les donnees de Test.
- Conserver le meme ordre des variables.

## Conclusion

Le lot Data fournit les donnees preparees
pour les modeles de prediction de la RUL
developpes dans le lot Machine Learning.
