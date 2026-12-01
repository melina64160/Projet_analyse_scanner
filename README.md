# Projet fil rouge : Analyse du phénotype tumoral visible au scanner
## Environnement

Les dépendances sont gérées avec [uv](https://docs.astral.sh/uv/) (`pyproject.toml` et `uv.lock`).

1. Installer uv (une seule fois) :
   curl -LsSf https://astral.sh/uv/install.sh | sh

2. Créer l'environnement (depuis la racine du projet) :
   uv sync

3. Utiliser l'environnement :
   - lancer une commande : `uv run python script.py`
   - ajouter une bibliothèque : `uv add nom_du_paquet`
   - notebooks : sélectionner le kernel `.venv` (ou lancer `uv run jupyter lab`)

PyTorch est installé en version CPU. PyRadiomics est installé depuis GitHub, car la version publiée sur PyPI ne s'installe pas avec Python 3.12.

## Données

Les données (51 Go) ne sont pas versionnées. Elles sont stockées dans `~/data/mydatalocal/`, seul dossier de `~/data` accessible en écriture sur la VM IFB. Pour les récupérer :

1. Télécharger le dataset, **depuis la racine du projet** (la commande `hf` est fournie par l'environnement uv) :
   uv run hf download linghs007/Longitudinal-CT --repo-type dataset --local-dir ~/data/mydatalocal/Longitudinal-CT

2. Décompresser les archives :
   mkdir -p ~/data/mydatalocal/Longitudinal-CT/Patient_unzip
   cd ~/data/mydatalocal/Longitudinal-CT/patients
   for f in *.zip; do unzip -q -n "$f" -d ../Patient_unzip/; done

3. Créer le raccourci dans le dépôt (depuis la racine du projet) :
   ln -s ~/data/mydatalocal/Longitudinal-CT data