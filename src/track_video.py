import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from split_shots import lire_plans, plan_par_image

RACINE = Path(__file__).resolve().parent.parent
CLASSES = [0, 32]      # 0 = person, 32 = sports ball (COCO)
CLASSE_BALLON = 32
TAILLE_ENTREE = 1280   # mesuré : à 640, le ballon disparaît
SEUIL = 0.1            # bas exprès : ByteTrack utilise aussi les détections faibles
CLASSE_PERSONNE = 0

# Phase 8.3 : avec un modèle réentraîné (joueurs.pt), les classes ne sont plus celles de COCO.
# Pour que TOUTE la suite du pipeline marche sans changement, on les « traduit » :
#   ball -> 32 (comme le ballon COCO) ; player, goalkeeper, referee -> 0 (comme person)
# et on garde le vrai nom dans une nouvelle colonne « role » (joueur / gardien / arbitre).
ROLES = {"player": "joueur", "goalkeeper": "gardien", "referee": "arbitre"}


def traduction_classes(modele):
    """Renvoie (classes à garder, {classe du modèle: (classe pipeline, rôle)})."""
    noms = {int(k): str(v).lower() for k, v in modele.names.items()}
    if "ball" not in noms.values():                 # modèle COCO d'origine
        return CLASSES, {0: (CLASSE_PERSONNE, "personne"), 32: (CLASSE_BALLON, "ballon")}
    table = {}
    for k, nom in noms.items():
        if nom == "ball":
            table[k] = (CLASSE_BALLON, "ballon")
        elif nom in ROLES:
            table[k] = (CLASSE_PERSONNE, ROLES[nom])
    return sorted(table), table


def main():
    # Arguments : 1) nom de la vidéo, 2) tracker (bytetrack.yaml ou botsort.yaml),
    #             3) modèle (facultatif : models/yolo26n.pt par défaut, ou models/joueurs.pt)
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    chemin_modele = Path(sys.argv[3]) if len(sys.argv) > 3 else RACINE / "models" / "yolo26n.pt"
    entree = RACINE / "data" / "videos" / nom
    # Un fichier de sortie par tracker, pour comparer les deux vidéos
    sortie = RACINE / "data" / "outputs" / f"{entree.stem}_{Path(tracker).stem}.mp4"
    # Toutes les boîtes suivies, image par image (réutilisé par check_id_switches.py)
    sortie_csv = sortie.with_suffix(".csv")

    if not chemin_modele.exists():
        sys.exit(f"Erreur : modèle introuvable : {chemin_modele}")
    modele = YOLO(str(chemin_modele))
    classes, table = traduction_classes(modele)
    print(f"Modèle : {chemin_modele.name}  classes suivies : "
          + ", ".join(f"{modele.names[k]} -> {table[k][1]}" for k in classes))
    roles_par_id = {}              # ID -> Counter des rôles vus (une piste peut hésiter joueur/gardien)

    cap = cv2.VideoCapture(str(entree))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {entree}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    codec = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(sortie), codec, fps, (largeur, hauteur))
    if not writer.isOpened():
        cap.release()
        sys.exit(f"Erreur : impossible de créer la vidéo : {sortie}")

    # Phase 8.4 : si split_shots.py a tourné, on ne suit que les plans LARGES,
    # et on remet le tracker à zéro au début de chaque plan (jamais de piste à travers une coupure).
    plans = lire_plans(entree.stem)
    numero_plan, est_large = plan_par_image(plans, total + 1000)
    if plans is not None:
        print(f"Plans : {int((plans['type'] == 'large').sum())} plans larges suivis sur {len(plans)}")
    # Le tracker recommence à l'ID 1 à chaque remise à zéro : on traduit (plan, ID du tracker)
    # en un ID unique pour toute la vidéo.
    id_global = {}
    plan_courant = None

    n = 0
    nb_images_par_id = Counter()   # ID -> nombre d'images où il apparaît
    classe_par_id = {}             # ID -> classe (0 personne, 32 ballon)
    premiere_image = {}            # ID -> numéro de l'image où il apparaît la 1re fois
    derniere_image = {}            # ID -> numéro de la dernière image où il est vu
    images_avec_ballon = 0
    lignes = []                    # une ligne par boîte suivie, pour le CSV
    debut = time.perf_counter()

    try:
        while True:
            ok, image = cap.read()
            if not ok:          # plus d'image : fin de la vidéo
                break

            if not est_large[n]:                # gros plan, ralenti, public : on n'analyse pas
                cv2.putText(image, "plan ignore", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                writer.write(image)
                n += 1
                continue

            # persist=True : le tracker garde sa mémoire d'une image à l'autre...
            # ...sauf à la 1re image d'un nouveau plan : persist=False = tracker neuf
            nouveau_plan = numero_plan[n] != plan_courant
            plan_courant = numero_plan[n]
            resultats = modele.track(image, persist=not nouveau_plan, tracker=tracker,
                                     imgsz=TAILLE_ENTREE, conf=SEUIL,
                                     classes=classes, verbose=False)
            boites = resultats[0].boxes

            if boites.id is not None:          # None quand aucun objet n'est suivi
                # zip : 1er ID avec 1re classe, 2e avec 2e, etc.
                for i, c, cf, (x1, y1, x2, y2) in zip(boites.id.tolist(), boites.cls.tolist(),
                                                      boites.conf.tolist(), boites.xyxy.tolist()):
                    i = id_global.setdefault((int(plan_courant), int(i)), len(id_global) + 1)
                    classe, role = table[int(c)]
                    lignes.append({"image": n, "plan": int(plan_courant), "id": int(i), "classe": classe, "role": role,
                                   "conf": round(cf, 3), "x1": round(x1, 1), "y1": round(y1, 1),
                                   "x2": round(x2, 1), "y2": round(y2, 1)})
                    nb_images_par_id[int(i)] += 1
                    classe_par_id[int(i)] = classe
                    roles_par_id.setdefault(int(i), Counter())[role] += 1
                    premiere_image.setdefault(int(i), n)   # écrit seulement la 1re fois
                    derniere_image[int(i)] = n             # écrasé à chaque image

            if any(table[int(c)][0] == CLASSE_BALLON for c in boites.cls.tolist()):
                images_avec_ballon += 1

            writer.write(resultats[0].plot())

            n += 1
            if n % 240 == 0:    # un message toutes les 10 s de vidéo
                print(f"{n}/{total} images traitées")
    finally:
        cap.release()
        writer.release()

    duree = time.perf_counter() - debut
    df = pd.DataFrame(lignes)
    if len(df):
        # Un seul rôle par piste : le plus fréquent (vote). Ex. 40 images « joueur », 3 « gardien » -> joueur
        role_final = {i: c.most_common(1)[0][0] for i, c in roles_par_id.items()}
        df["role"] = df["id"].map(role_final)
    df.to_csv(sortie_csv, index=False)
    ids_longs = [i for i, k in nb_images_par_id.items() if k >= fps]   # présents au moins 1 s
    ids_ballon = [i for i, c in classe_par_id.items() if c == CLASSE_BALLON]
    ids_personnes_longs = [i for i in ids_longs if classe_par_id[i] == CLASSE_PERSONNE]

    print(f"Tracker : {tracker}")
    print(f"Terminé : {n} images en {duree:.0f} s ({n / duree:.1f} images/s)")
    print(f"Vidéo annotée : {sortie}")
    print(f"Pistes (CSV)  : {sortie_csv}")
    print(f"Ballon suivi sur {images_avec_ballon}/{n} images")
    print(f"IDs uniques : {len(nb_images_par_id)}")
    print(f"  dont présents au moins 1 s : {len(ids_longs)}")
    print(f"  dont attribués au ballon   : {len(ids_ballon)}")
    print(f"Personnes suivies au moins 1 s : {len(ids_personnes_longs)}")
    if len(df):
        longs = df[df["id"].isin(ids_personnes_longs)].drop_duplicates("id")
        print("  par rôle :", longs["role"].value_counts().to_dict())
    print()
    print("Les 20 IDs les plus durables :")
    print("   ID  rôle      images   apparition -> disparition")
    for i, k in nb_images_par_id.most_common(20):
        nom_classe = roles_par_id[i].most_common(1)[0][0]
        t1 = premiere_image[i] / fps
        t2 = derniere_image[i] / fps
        print(f"{i:5d}  {nom_classe:8s}  {k:6d}   {t1:5.1f} s -> {t2:5.1f} s")


if __name__ == "__main__":
    main()
