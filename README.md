# Projet fil rouge : Analyse du phénotype tumoral visible au scanner
## Environnement

Les dépendances sont gérées avec [uv](https://docs.astral.sh/uv/). Créer l'environnement (depuis la racine du projet) :
   - Pour CPU: `uv sync --extra cpu`
   - pour GPU nvidia: `uv sync --extra cuda`

## Données

Les données font 51 Go. Elles sont stockées dans `~/data`:

1. Téléchargez le dataset (plus disponible sur HuggingFace), data doit contenir `patients` ([data/patients](data/patients))

2. Décompresser les archives  :
   utilisez `uv run data/unzip.py`
