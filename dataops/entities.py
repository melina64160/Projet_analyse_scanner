from dataclasses import dataclass
import os
from typing import List, Optional
import json
import pandas as pd
import pickle as pckl
import tqdm

@dataclass
class Lesion:
    id: int
    id_patient: str
    type: str
    target: bool
    use_for_challenge: bool
@dataclass
class LesionBL(Lesion):
    cog:List[float]
    cog_propagated: Optional[List[float]]
    img_id: int
    volume: float
@dataclass
class LesionFU(Lesion):
    cog:Optional[List[float]]
    cog_backpropagated: Optional[List[float]]
    img_id: int
    volume: float
    topology_class: str
    merged_into: int | None
    linking_unclear: bool

@dataclass
class Patient:
    id: str
    BL: List[LesionBL]
    FU: List[LesionFU]
    split: str | None

def load_patient(directory: str, split_json_path: str) -> list[Patient]:
    """
    Charge tout les patients du jeu de donné à partir du dossier data/patients_unzip/ contenant tout les dossier nommée <id_patient>.
    """
    # fct pour transformer "x y z" en [x,y,z]
    parse_cog = lambda cog_str: [float(coord) for coord in cog_str.split()]


    dict_split = {}
    with open(split_json_path, 'r') as f:
        dict_split = json.load(f)
    invert_dict_split = {}
    for key, list_patient in dict_split.items():
        for patient_id in list_patient:
            invert_dict_split[patient_id] = key

    patients = []
    for patient_id in tqdm.tqdm(os.listdir(directory)):
        patient_dir = os.path.join(directory, patient_id)
        list_files = os.listdir(patient_dir)

        # Récupération du split pour ce patient
        split = invert_dict_split.get(patient_id)

        # Initialisation des listes pour les lésions BL et FU
        lesions_BL = []
        lesions_FU = []

        # Lecture du fichier CSV pour ce patient
        csv_path = os.path.join(patient_dir, f"inputsTr/{patient_id}.csv")
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            id = row['lesion_id']
            type = row['lesion_type']
            target = row['target_lesion']
            use_for_challenge = row['use_for_challenge']
            if row['topology_class'] != "NEWLYAPPEARING":
                # Si la lésion est "NEWLYAPPEARING", on ne crée pas de version BL
                BL_version = LesionBL(
                    id=id,
                    id_patient=patient_id,
                    type=type,
                    target=target,
                    use_for_challenge=use_for_challenge,
                    cog=parse_cog(row['cog_bl']),
                    cog_propagated=parse_cog(row['cog_propagated']) if not pd.isna(row['cog_propagated']) else None, # certaine lésions n'ont pas de cog_propagated,  
                    img_id=row['img_id_bl'],
                    volume=row['volume_bl'])
                lesions_BL.append(BL_version)
            FU_version = LesionFU(
                id=id,
                id_patient=patient_id,
                type=type,
                target=target,
                use_for_challenge=use_for_challenge,
                cog=parse_cog(row['cog_fu']) if not pd.isna(row['cog_fu']) else None, # Si la colonne est a propos d'une lesion "DISAPPEARING", alors c'est le seul cas où cog_fu est NaN, donc on met None
                cog_backpropagated=parse_cog(row['cog_backpropagated']) if not pd.isna(row['cog_backpropagated']) else None, # Si la colonne est a propos d'une lesion "NEWLYAPPEARING", alors c'est le seul cas ou cog_backpropagated est renseigné
                img_id=row['img_id_fu'],
                volume=row['volume_fu'],
                topology_class=row['topology_class'],
                merged_into=int(row['merged_into']) if not pd.isna(row['merged_into']) else None, # Si la lésion n'est pas "MERGING", alors merged_into est NaN, donc on met None
                linking_unclear= row['linking_unclear'] if 'linking_unclear' in row.keys() else True # Les ID 38db3aed92 et 8fc4c7ab44 n'ont pas de colonne linking_unclear, donc on met True par défaut pour ces patients 
            )
            lesions_FU.append(FU_version)

        # Création de l'objet Patient et ajout à la liste
        patient = Patient(
            id=patient_id,
            BL=lesions_BL,
            FU=lesions_FU,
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
    patients = load_patient("./data/Patient_unzip", "./data/data_split.json")
    unique_topology_classes = set()
    for patient in patients:
        for lesion in patient.FU:
            unique_topology_classes.add(lesion.topology_class)
    print(f"Classes de topologie uniques : {unique_topology_classes}")
    save_patients(patients, "./data/patients.pkl")
    # Anomalie du Dataset
    print("\nPRESENTATION D'ANOMALIES BENIGNE SUR LE DATASET:")
    # -- Lésions BL avec cog_propagated=None
    print("\n- Anomalie: Des lésions BL ne possedent pas de valeur pour cog_propagated")
    for patient in patients:
        count_cog_propagated_none = sum(1 for lesion in patient.BL if lesion.cog_propagated is None)
        if any(lesion.cog_propagated is None for lesion in patient.BL):
            print(f"\tPatient ID: {patient.id}, Nombre de lésions BL: {len(patient.BL)}, Nombre de lésions FU: {len(patient.FU)}, Split: {patient.split}", end=" | ")
            print(f"Nombre de lésions BL avec cog_propagated=None: {count_cog_propagated_none}")

    #-- Deux patients sans la colonne linking_unclear (38db3aed92 et 8fc4c7ab44) 
    print("\n- Anomalie: Des patients ne possèdent pas la colonne linking_unclear")
    for patient in patients:
        if patient.id in ["38db3aed92", "8fc4c7ab44"]:
            print(f"\tPatient ID: {patient.id} n'a pas de colonne linking_unclear")


    #-- Detection d'anomalies dans les attributs des patients et lésions
    for patient in patients:
        # on verifier le type des attributs de chaque attributs
        assert isinstance(patient.id, str), f"Patient ID should be a string, got {type(patient.id)}"
        assert isinstance(patient.BL, list), f"Patient BL should be a list, got {type(patient.BL)}"
        assert isinstance(patient.FU, list), f"Patient FU should be a list, got {type(patient.FU)}"
        assert isinstance(patient.split, str), f"Patient split should be a string, got {type(patient.split)}"
        for lesion in patient.BL:
            assert isinstance(lesion.id, int), f"Lesion ID should be an int, got {type(lesion.id)}"
            assert isinstance(lesion.id_patient, str), f"Lesion id_patient should be a string, got {type(lesion.id_patient)}"
            assert isinstance(lesion.type, str), f"Lesion type should be a string, got {type(lesion.type)}"
            assert isinstance(lesion.target, bool), f"Lesion target should be a bool, got {type(lesion.target)}"
            assert isinstance(lesion.use_for_challenge, bool), f"Lesion use_for_challenge should be a bool, got {type(lesion.use_for_challenge)}"
            assert isinstance(lesion.cog, (list, type(None))), f"Lesion cog should be a list or None, got {type(lesion.cog)}"
            assert isinstance(lesion.cog_propagated, (list, type(None))), f"Lesion cog_propagated should be a list or None, got {type(lesion.cog_propagated)}"
            assert isinstance(lesion.img_id, int), f"Lesion img_id should be an int, got {type(lesion.img_id)}"
            assert isinstance(lesion.volume, float), f"Lesion volume should be a float, got {type(lesion.volume)}"
        for lesion in patient.FU:
            assert isinstance(lesion.id, int), f"Lesion ID should be an int, got {type(lesion.id)}"
            assert isinstance(lesion.id_patient, str), f"Lesion id_patient should be a string, got {type(lesion.id_patient)}"
            assert isinstance(lesion.type, str), f"Lesion type should be a string, got {type(lesion.type)}"
            assert isinstance(lesion.target, bool), f"Lesion target should be a bool, got {type(lesion.target)}"
            assert isinstance(lesion.use_for_challenge, bool), f"Lesion use_for_challenge should be a bool, got {type(lesion.use_for_challenge)}"
            assert isinstance(lesion.cog, (list, type(None))), f"Lesion cog should be a list or None, got {type(lesion.cog)}"
            assert isinstance(lesion.cog_backpropagated, (list, type(None))), f"Lesion cog_backpropagated should be a list or None, got {type(lesion.cog_backpropagated)}"
            assert isinstance(lesion.img_id, int), f"Lesion img_id should be an int, got {type(lesion.img_id)}"
            assert isinstance(lesion.volume, float), f"Lesion volume should be a float, got {type(lesion.volume)}"
            assert isinstance(lesion.topology_class, str), f"Lesion topology_class should be a string, got {type(lesion.topology_class)}"
            assert isinstance(lesion.merged_into, (int, type(None))), f"Lesion merged_into should be an int or None, got {type(lesion.merged_into)}"
            assert isinstance(lesion.linking_unclear, bool), f"Lesion linking_unclear should be a bool, got {type(lesion.linking_unclear)}"