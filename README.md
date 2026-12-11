# PredictMaint AI

## Informations du projet
- Etablissement : EMSI
- Annee universitaire : 2026-2027
- Filiere : 5IADM
- Code sujet : B11
- Encadrant : Pr. Nassim Bout

## Equipe
- Imane Mtal
- Safae Assal

## Sujet
Maintenance predictive a partir de signaux de capteurs.

## Objectif
Predire la duree de vie utile restante (RUL) des
equipements industriels avec le dataset NASA C-MAPSS.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Docker

## Methodologie
Scrum adapte au binome.

## Langue de travail
Francais.

## Lot Data - Imane Mtal

### Objectif

Préparer les données des capteurs industriels pour
la prédiction de la durée de vie restante (RUL)
des moteurs à l'aide du Machine Learning.

### Dataset

NASA C-MAPSS FD001.

Source :
https://zenodo.org/records/15346912

Placer les fichiers suivants dans data/raw/ :

- train_FD001.txt
- test_FD001.txt
- RUL_FD001.txt

### Fonctionnalités réalisées

- Chargement des données.
- Analyse exploratoire des capteurs.
- Calcul de la RUL.
- Nettoyage des données.
- Création des variables temporelles.
- Normalisation avec StandardScaler.
- Séparation des données par moteur.
- Génération des séquences LSTM de 30 cycles.
- Validation automatisée avec Pytest.
- Génération du rapport de qualité JSON.
- Dockerisation du pipeline Data.

### Technologies utilisées

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Pytest
- Docker
- Git et GitHub

### Installation locale

    pip install -r requirements-data.txt

### Exécution du pipeline Data

    python src/prepare_mvp_data.py

### Rapport de validation

    python src/generate_validation_report.py

### Exécution avec Docker

    docker compose -f docker-compose.data.yml build
    docker compose -f docker-compose.data.yml up

### Tests automatisés

    python -m pytest tests/test_preprocessing.py tests/test_data_pipeline.py tests/test_sequences.py -v

### Résultats obtenus

| Indicateur | Résultat |
|---|---|
| Moteurs Train | 80 |
| Moteurs Validation | 20 |
| Moteurs Test | 100 |
| Fenêtre temporelle | 30 cycles |
| Tests automatisés prévus | 29 |
| Exécution locale observée | 92,35 secondes |
| Exécution Docker observée | 47,41 secondes |
| Réduction du temps observée | 48,66 % |
| Image Docker | predictmaintai-data:1.0 |
| Statut du conteneur | Exited (0) |

### Documentation technique

- [Guide Data](docs/DATA_GUIDE.md)
- [Guide Docker](docs/DOCKER_GUIDE.md)
- [Rapport de validation](docs/data_validation_report.json)

### Gestion du projet

https://github.com/users/imanemtal26-wq/projects/5

### Conclusion du lot Data

Le pipeline Data est opérationnel localement
et dans Docker. Il fournit les données nécessaires
aux modèles de prédiction de la RUL.

L'entraînement et l'évaluation des modèles
relèvent du lot Machine Learning de Safae Assal.

