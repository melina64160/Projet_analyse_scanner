# Projet fil rouge : Analyse du phénotype tumoral visible au scanner
## Environnement

Les dépendances sont gérées avec [uv](https://docs.astral.sh/uv/). Créer l'environnement (depuis la racine du projet) :
   - Pour CPU: `uv sync --extra cpu`
   - pour GPU nvidia: `uv sync --extra cuda`

## Données

Les données (51 Go) ne sont pas versionnées. Elles sont stockées dans `~/data/mydatalocal/`, seul dossier de `~/data` accessible en écriture sur la VM IFB. Pour les récupérer :

1. Télécharger le dataset, **depuis la racine du projet** (la commande `hf` est fournie par l'environnement uv) :
   `uv run hf download linghs007/Longitudinal-CT --repo-type dataset --local-dir ~/data/mydatalocal/Longitudinal-CT`

2. Décompresser les archives (avec Python, car `unzip` n'est pas installé sur la VM IFB ; les patients déjà décompressés sont ignorés) :

```bash
cd ~/data/mydatalocal/Longitudinal-CT
python3 -c "
import glob, os, zipfile
for f in sorted(glob.glob('patients/*.zip')):
    if not os.path.isdir(os.path.join('Patient_unzip', os.path.basename(f)[:-4])):
        zipfile.ZipFile(f).extractall('Patient_unzip')
"
```

3. Créer le raccourci dans le dépôt (depuis la racine du projet) :
   ln -s ~/data/mydatalocal/Longitudinal-CT data