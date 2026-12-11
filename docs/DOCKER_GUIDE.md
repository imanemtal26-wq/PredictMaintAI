
# PredictMaintAI - Guide Docker Data

## Responsable
Imane Mtal
PFA B11 - EMSI 2026/2027

## 1. Objectif

Dockerisation du pipeline Data afin de garantir
la portabilite et la reproductibilite du projet.

## 2. Prerequis

- Docker Desktop
- Docker Compose
- Dataset NASA C-MAPSS FD001 dans data/raw/

## 3. Fichiers de configuration

- Dockerfile.data
- requirements-data.txt
- Dockerfile.data.dockerignore
- docker-compose.data.yml

## 4. Construction de l'image

docker compose -f docker-compose.data.yml build

## 5. Execution du pipeline

docker compose -f docker-compose.data.yml up

## 6. Verification du conteneur

docker compose -f docker-compose.data.yml ps -a

## 7. Consultation des resultats

docker logs predictmaintai-data

## 8. Resultats obtenus

- Image : predictmaintai-data:1.0
- Image ID : 106256e9e3c7
- Taille observee : 836 MB
- Python : 3.11
- Statut du conteneur : Exited (0)
- Execution locale : 92.35 secondes
- Execution Docker : 47.41 secondes
- Reduction du temps observe : 48.66 %

## 9. Donnees generees

- Donnees nettoyees et normalisees
- Variables temporelles
- Sequences LSTM
- Scaler
- Graphiques exploratoires

## 10. Conclusion

Le pipeline Data est operationnel dans Docker.
Les donnees preparees sont disponibles pour
le lot Machine Learning de Safae Assal.

Les performances observees dependent
de la machine et des conditions d'execution.
