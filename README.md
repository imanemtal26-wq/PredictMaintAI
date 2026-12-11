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



---

## Lot Machine Learning et maintenance prédictive

**Responsable : Safae Assal**

### Objectifs

- Prédiction de la durée de vie restante (RUL).
- Entraînement d'une baseline de régression linéaire.
- Développement et optimisation du Random Forest.
- Évaluation des modèles sur des moteurs indépendants.
- Développement d'un dashboard interactif Streamlit.
- Mise en place d'alertes indicatives de maintenance.

### Environnement technique

- Python 3.13.3
- NumPy 2.5.5
- Pandas 3.1.2
- Scikit-learn 1.10.0
- Streamlit 1.68.0
- Joblib
- Matplotlib
- Pytest
- Docker et Docker Compose

### Installation des dépendances ML

```bash
python -m pip install -r requirements-ml.txt
```

### Préparation des données

Dataset : NASA C-MAPSS FD001.

Les données brutes doivent être placées dans data/raw.

Le pipeline Data est réalisé par Imane Mtal.

```bash
python src/prepare_mvp_data.py
```

Données exploitées :

- 16 561 observations d'entraînement.
- 4 070 observations de validation, dont 3 490 évaluées.
- 13 096 observations de test.
- 77 variables explicatives.
- 80 moteurs d'entraînement.
- 20 moteurs de validation.
- 100 moteurs de test indépendants.

### Pipeline automatique Machine Learning

```bash
python src/run_ml_pipeline.py
```

Le pipeline réalise automatiquement :

1. Entraînement de la régression linéaire.
2. Visualisation de la baseline.
3. Entraînement Random Forest.
4. Optimisation des hyperparamètres.
5. Comparaison des modèles.
6. Évaluation finale.
7. Visualisation des performances finales.
8. Exécution des tests automatisés.

Résultats de validation locale :

- Étapes réussies : 8/8.
- Tests réussis : 77/77.
- Durée totale mesurée : 438,36 secondes.
- Trois configurations ML sauvegardées.

### Performances sur le jeu de validation

| Modèle | MAE | RMSE | R2 | NASA Score |
|---|---:|---:|---:|---:|
| Baseline | 25.40 | 32.14 | 0.6955 | 301276.03 |
| RF initial | 22.04 | 31.70 | 0.7039 | 3898135.32 |
| RF optimisé | 21.70 | 30.06 | 0.7337 | 359174.97 |

### Évaluation finale sur 100 moteurs

| Modèle | MAE | RMSE | R2 | NASA Score |
|---|---:|---:|---:|---:|
| Baseline | 27.78 | 34.08 | 0.3274 | 11463.82 |
| RF initial | 23.57 | 34.36 | 0.3164 | 931968.48 |
| RF optimisé | 24.69 | 32.90 | 0.3732 | 26298.99 |

Le Random Forest optimisé obtient le meilleur RMSE
et le meilleur coefficient R2 sur le jeu de test.

La régression linéaire conserve le meilleur NASA Score.
Elle est proposée par défaut dans le dashboard selon
les résultats du jeu de validation.

### Dashboard Streamlit

```bash
python -m streamlit run dashboard/app.py
```

Adresse locale :

http://localhost:8501

Fonctionnalités :

- Sélection parmi 100 moteurs.
- Sélection parmi trois configurations ML.
- Affichage de la RUL réelle et prédite.
- Calcul de l'erreur absolue.
- Visualisation temporelle des capteurs.
- Comparaison des performances des modèles.
- Alertes indicatives de maintenance.
- Export des résultats au format CSV.

### Système d'alertes

| RUL prédite | Niveau |
|---|---|
| RUL < 20 cycles | CRITIQUE |
| 20 <= RUL <= 50 cycles | ATTENTION |
| RUL > 50 cycles | NORMAL |

Ces seuils sont indicatifs et correspondent à un prototype
académique. Ils ne constituent pas des seuils industriels validés.

### Tests automatisés

```bash
python -m pytest tests/ -v
```

| Lot | Tests réussis en local |
|---|---:|
| Data | 29/29 |
| Baseline | 12/12 |
| Random Forest | 16/16 |
| Intégration ML et dashboard | 20/20 |
| Total | 77/77 |

### Dockerisation du lot ML

Fichiers de configuration :

- Dockerfile.ml
- Dockerfile.ml.dockerignore
- docker-compose.ml.yml
- requirements-ml.txt

Validation de la configuration :

```bash
docker compose -f docker-compose.ml.yml config --quiet
```

Construction de l'image :

```bash
docker compose -f docker-compose.ml.yml build
```

Préparation des données dans Docker :

```bash
docker compose -f docker-compose.ml.yml run --rm ml python src/prepare_mvp_data.py
```

Exécution du pipeline ML dans Docker :

```bash
docker compose -f docker-compose.ml.yml run --rm ml python src/run_ml_pipeline.py
```

Lancement du dashboard :

```bash
docker compose -f docker-compose.ml.yml up -d
```

Adresse du dashboard Docker :

http://localhost:8503

Arrêt du service :

```bash
docker compose -f docker-compose.ml.yml down
```

Les volumes Docker isolent les données traitées,
les modèles et les rapports générés.

### Limites et perspectives

- Le modèle LSTM facultatif est reporté en raison
  des ressources matérielles insuffisantes.
- Le pipeline ML et les 77 tests sont validés en local.
- Les fichiers de configuration Docker sont préparés.
- La construction et l'exécution réelle du conteneur ML
  restent à valider sur un ordinateur disposant
  de suffisamment d'espace disque.
- La compatibilité des dépendances dans Linux reste
  à confirmer lors de la construction.
- Les prédictions et alertes nécessitent une validation
  industrielle avant toute utilisation opérationnelle.

### Répartition des responsabilités

| Membre | Responsabilité |
|---|---|
| Imane Mtal | Data, preprocessing, variables temporelles, normalisation et séquences |
| Safae Assal | Machine Learning, optimisation, évaluation, dashboard, alertes et intégration |

