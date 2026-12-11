
# PredictMaintAI - Démonstration du lot Data

Responsable : Imane Mtal
PFA B11 - EMSI 2026/2027

## 1. Présentation du dataset

NASA C-MAPSS FD001 : signaux de capteurs
de moteurs et estimation de la RUL.

## 2. Exécution du MVP Data

python src/prepare_mvp_data.py

## 3. Validation des données

python src/generate_validation_report.py

## 4. Exécution dans Docker

docker compose -f docker-compose.data.yml up

## 5. Vérification du conteneur

docker compose -f docker-compose.data.yml ps -a

## 6. Résultats observés

- 80 moteurs pour l'entraînement.
- 20 moteurs pour la validation.
- 100 moteurs pour le test.
- Fenêtres temporelles de 30 cycles.
- Exécution locale : 92,35 secondes.
- Exécution Docker : 47,41 secondes.
- Statut Docker : Exited (0).

## 7. Conclusion

Le pipeline Data est opérationnel localement
et dans Docker.

Les données sont préparées pour les modèles
de prédiction de la durée de vie restante.
