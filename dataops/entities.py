from dataclasses import dataclass
from enum import StrEnum
import os
from typing import List, Optional
import json
import pandas as pd
import pickle as pckl
import tqdm
class TopologyClass(StrEnum):
    NEWLYAPPEARING = "NEWLYAPPEARING"
    DISAPPEARING = "DISAPPEARING"
    MERGING = "MERGING"
    UNCHANGED = "UNCHANGED"

class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "val"
    TEST = "test"

@dataclass
class Lesion:
    id: int
    id_patient: str
    type: str
    use_for_challenge: bool
    cog:tuple[float, float, float]
    img_id: int
    volume: float

@dataclass
class LesionBL(Lesion):
    cog_propagated: tuple[float, float, float] | None # certaine lésions n'ont pas de cog_propagated
    target: bool
@dataclass
class LesionFU(Lesion):
    cog_backpropagated: tuple[float, float, float] | None # Renseigné uniquement dans le cas NEWLYAPPEARING, pour les autres cas il est None
    linking_unclear: bool # Les ID 38db3aed92 et 8fc4c7ab44 n'ont pas de colonne linking_unclear, donc on met True par défaut pour ces patients (Hypothese).
@dataclass
class LesionEvolution:
    topology_class: TopologyClass
    BL: list[LesionBL] | None # Dans le cas MERGING, il peut y avoir plusieurs lésions BL qui fusionnent en une seule lésion FU, donc on utilise une liste de LesionBL.
    FU: list[LesionFU] | None


@dataclass
class Patient:
    id: str
    split: Split | None # Obligé de mettre «| None» car la methode "get" du dictionnaire peut renvoyer None, sinon cela crée une erreur de type.
    evolutions: List[LesionEvolution]
    def get_bl(self) -> List[LesionBL]:
        bl_lesions = []
        for evolution in self.evolutions:
            if evolution.BL is not None:
                bl_lesions.extend(evolution.BL)
        return bl_lesions
    def get_fu(self) -> List[LesionFU]:
        fu_lesions = []
        for evolution in self.evolutions:
            if evolution.FU is not None:
                fu_lesions.extend(evolution.FU)
        return fu_lesions

def parse_cog(cog_str: str) -> tuple[float, float, float]:
    """
    Transforme une chaîne de caractères "x y z" en un tuple (x, y, z) de flottants.
    """
    if cog_str is None or pd.isna(cog_str):
        raise ValueError("Le centre de gravité ne peut pas être None ou NaN.")
    coords = [float(coord) for coord in cog_str.split()]
    if len(coords) != 3: # raise ValueError nécessaire pour éviter les erreurs de type lors de la création des objets LesionBL et LesionFU
        raise ValueError(f"Un centre de gravité doit contenir exactement 3 coordonnées, mais {len(coords)} ont été fournies: {cog_str}")
    return coords[0], coords[1], coords[2]

def load_patients(directory: str, split_json_path: str) -> list[Patient]:
    """
    Charge tout les patients du jeu de donné à partir du dossier data/patients_unzip/ contenant tout les dossier nommée <id_patient>.
    """
    # Chargement du fichier JSON contenant les splits
    dict_split = {}
    with open(split_json_path, 'r') as f:
        dict_split = json.load(f)
    invert_dict_split = {}
    for key, list_patient in dict_split.items():
        for patient_id in list_patient:
            invert_dict_split[patient_id] = key

    # On parcourt tous les dossiers de patients dans le répertoire spécifié
    patients = []
    for patient_id in tqdm.tqdm(os.listdir(directory)):
        patient_dir = os.path.join(directory, patient_id)
        # Récupération du split pour ce patient
        split = invert_dict_split.get(patient_id)
        split = Split(split)

        # Initialisation des listes pour stocker les évolutions de lésions pour ce patient
        evolutions = []        
        # Lecture du fichier CSV pour ce patient
        csv_path = os.path.join(patient_dir, f"inputsTr/{patient_id}.csv")
        df = pd.read_csv(csv_path)
        merging_dict = {} # utilisé uniquement si le patient a des lésions MERGING, pour stocker les lésions BL correspondantes à chaque lésion FU
        for i , row in df.iterrows():
            # print(f"Patient {csv_path}, Lésion {row['lesion_id']}: {row['topology_class']}\n", end="\r")
            # Élément pour les attributs de Lesion, la classe abstraite
            id = row['lesion_id']
            type = row['lesion_type']
            use_for_challenge = row['use_for_challenge']
            cog_propagated = parse_cog(row['cog_propagated']) if pd.notna(row['cog_propagated']) else None
            # Classification de l'evolutions de la lésion
            topology_class = TopologyClass(row['topology_class'])
            # Création des objets LesionBL et LesionFU
            if topology_class == TopologyClass.NEWLYAPPEARING:
                volume_fu = row['volume_fu']
                img_id_fu = row['img_id_fu']
                cog_fu = parse_cog(row['cog_fu'])
                cog_backpropagated = parse_cog(row['cog_backpropagated']) if pd.notna(row['cog_backpropagated']) else None # certaines lésions n'ont pas de cog_backpropagated alors qu'elles devraient en avoir un, donc on met None par défaut pour ces lésions (Hypothèse).
                linking_unclear = row['linking_unclear'] if 'linking_unclear' in row else True  # Hypothèse pour les patients sans cette colonne
                lesion_FU = LesionFU(
                    id=id,
                    id_patient=patient_id,
                    type=type,
                    use_for_challenge=use_for_challenge,
                    cog=cog_fu,
                    cog_backpropagated=cog_backpropagated,
                    img_id=img_id_fu,
                    volume=volume_fu,
                    linking_unclear=linking_unclear
                )
                lesion_s_BL = None  # Pour les lésions NEWLYAPPEARING, il n'y a pas de lésion BL correspondante
                
                # creation de l'objet LesionEvolution
                evolution = LesionEvolution(topology_class=topology_class,BL=lesion_s_BL,FU=[lesion_FU])
                evolutions.append(evolution)
            elif topology_class == TopologyClass.DISAPPEARING:
                volume_bl = row['volume_bl']
                img_id_bl = row['img_id_bl']
                cog_bl = parse_cog(row['cog_bl'])
                target = row['target_lesion']
                lesion_s_BL = LesionBL(
                    id=id,
                    id_patient=patient_id,
                    type=type,
                    target=target,
                    use_for_challenge=use_for_challenge,
                    cog=cog_bl,
                    cog_propagated=cog_propagated,
                    img_id=img_id_bl,
                    volume=volume_bl
                )
                lesion_FU = None  # Pour les lésions DISAPPEARING, il n'y a pas de lésion FU correspondante
                # creation de l'objet LesionEvolution
                evolution = LesionEvolution(topology_class=topology_class,BL=[lesion_s_BL],FU=lesion_FU)
                evolutions.append(evolution)
            elif topology_class == TopologyClass.UNCHANGED:
                volume_bl = row['volume_bl']
                img_id_bl = row['img_id_bl']
                cog_bl = parse_cog(row['cog_bl'])
                target = row['target_lesion']
                lesion_s_BL = LesionBL(id=id,id_patient=patient_id,type=type,target=target,use_for_challenge=use_for_challenge,
                                      cog=cog_bl,
                                      cog_propagated=cog_propagated,
                                      img_id=img_id_bl,
                                      volume=volume_bl)
                volume_fu = row['volume_fu']
                img_id_fu = row['img_id_fu']
                cog_fu = parse_cog(row['cog_fu'])
                linking_unclear = row['linking_unclear'] if 'linking_unclear' in row else True  # Hypothèse pour les patients sans cette colonne
                lesion_FU = LesionFU(id=id,id_patient=patient_id,type=type,use_for_challenge=use_for_challenge,
                                     cog=cog_fu,
                                     cog_backpropagated=None,  # Pour les lésions UNCHANGED, il n'y a pas de cog_backpropagated
                                     img_id=img_id_fu,
                                     volume=volume_fu,
                                     linking_unclear=linking_unclear)
                
                # creation de l'objet LesionEvolution
                evolution = LesionEvolution(topology_class=topology_class,BL=[lesion_s_BL],FU=[lesion_FU])
                evolutions.append(evolution)
            elif topology_class == TopologyClass.MERGING:
                merged_into = int(row['merged_into'])                
                if merged_into not in merging_dict: # si la clé n'existe pas encore dans le dictionnaire, on l'initialise avec une liste vide
                    merging_dict[merged_into] = {'BL': [], 'FU': None}
                # Pour les lésions MERGING, on peut avoir plusieurs lésions BL qui fusionnent en une seule lésion FU
                volume_fu = row['volume_fu']
                img_id_fu = row['img_id_fu']
                cog_fu = parse_cog(row['cog_fu'])
                linking_unclear = row['linking_unclear'] if 'linking_unclear' in row else True  # Hypothèse pour les patients sans cette colonne
                merging_dict[merged_into]['FU'] = LesionFU(
                    id=id,
                    id_patient=patient_id,
                    type=type,
                    use_for_challenge=use_for_challenge,
                    cog=cog_fu,
                    cog_backpropagated=None,  # Pour les lésions MERGING, il n'y a pas de cog_backpropagated
                    img_id=img_id_fu,
                    volume=volume_fu,
                    linking_unclear=linking_unclear
                )
                # On récupère les lésions BL correspondantes à partir du dictionnaire merging_dict
                merging_dict[merged_into]['BL'].append(LesionBL(
                    id=id,
                    id_patient=patient_id,
                    type=type,
                    use_for_challenge=use_for_challenge,
                    cog=parse_cog(row['cog_bl']),
                    cog_propagated=None,
                    img_id=row['img_id_bl'],
                    volume=row['volume_bl'],
                    target=row['target_lesion']
                ))
            else:
                print(f"Classe de topologie inconnue pour la lésion {id} du patient {patient_id}: {topology_class}")
                lesion_s_BL = None
                lesion_FU = None

        # On crée les évolutions pour les lésions MERGING à partir du dictionnaire merging_dict
        for merged_into, lesions in merging_dict.items():
            lesion_s_BL = lesions['BL']
            lesion_FU = lesions['FU']
            evolution = LesionEvolution(topology_class=TopologyClass.MERGING,BL=lesion_s_BL,FU=[lesion_FU])
            evolutions.append(evolution)
        # Création de l'objet Patient et ajout à la liste
        patient = Patient(
            id=patient_id,
            evolutions=evolutions,
            split=split
            )
        
        patients.append(patient)
    print(f"Nombre de patients chargés : {len(patients)}")
    return patients

def save_patients(patients, file_path):
    """
    Sauvegarde la liste des patients dans un fichier pickle.
    """
    with open(file_path, 'wb') as f:
        pckl.dump(patients, f)

if __name__ == "__main__":
    patients = load_patients("./data/Patient_unzip", "./data/data_split.json")
    unique_topology_classes = set()
    for patient in patients:
        for evolution in patient.evolutions:
            unique_topology_classes.add(evolution.topology_class)
    print(f"Classes de topologie uniques dans le dataset : {unique_topology_classes}")
    save_patients(patients, "./data/patients.pkl")
    # Anomalie du Dataset
    print("\nPRESENTATION D'ANOMALIES BENIGNE SUR LE DATASET:")
    # -- Lésions BL avec cog_propagated=None
    print("\n- Anomalie: Des lésions BL ne possedent pas de valeur pour cog_propagated")
    for patient in patients:
        for evolution in patient.evolutions:
            if evolution.BL is not None:
                for lesion_bl in evolution.BL:
                    if lesion_bl.cog_propagated is None:
                        print(f"\tPatient ID: {patient.id}\tLésion ID: {lesion_bl.id} n'a pas de valeur pour cog_propagated")
    #-- Deux patients sans la colonne linking_unclear (38db3aed92 et 8fc4c7ab44) 
    print("\n- Anomalie: Des patients ne possèdent pas la colonne linking_unclear")
    for patient in patients:
        if patient.id in ["38db3aed92", "8fc4c7ab44"]:
            print(f"\tPatient ID: {patient.id} n'a pas de colonne linking_unclear")

