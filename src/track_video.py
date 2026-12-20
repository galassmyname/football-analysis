import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent
CLASSES = [0, 32]  # 0 = person, 32 = sports ball (COCO)
CLASSE_BALLON = 32
TAILLE_ENTREE = 1280  # mesuré : à 640, le ballon disparaît
SEUIL = 0.1  # bas exprès : ByteTrack utilise aussi les détections faibles
CLASSE_PERSONNE = 0


def main():
    # Arguments : 1) nom de la vidéo, 2) tracker (bytetrack.yaml ou botsort.yaml)
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    entree = RACINE / "data" / "videos" / nom
    # Un fichier de sortie par tracker, pour comparer les deux vidéos
    sortie = RACINE / "data" / "outputs" / f"{entree.stem}_{Path(tracker).stem}.mp4"
    # Toutes les boîtes suivies, image par image (réutilisé par check_id_switches.py)
    sortie_csv = sortie.with_suffix(".csv")

    modele = YOLO(str(RACINE / "models" / "yolo26n.pt"))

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

    n = 0
    nb_images_par_id = Counter()  # ID -> nombre d'images où il apparaît
    classe_par_id = {}  # ID -> classe (0 personne, 32 ballon)
    premiere_image = {}  # ID -> numéro de l'image où il apparaît la 1re fois
    derniere_image = {}  # ID -> numéro de la dernière image où il est vu
    images_avec_ballon = 0
    lignes = []  # une ligne par boîte suivie, pour le CSV
    debut = time.perf_counter()

    try:
        while True:
            ok, image = cap.read()
            if not ok:  # plus d'image : fin de la vidéo
                break

            # persist=True : le tracker garde sa mémoire d'une image à l'autre
            resultats = modele.track(
                image,
                persist=True,
                tracker=tracker,
                imgsz=TAILLE_ENTREE,
                conf=SEUIL,
                classes=CLASSES,
                verbose=False,
            )
            boites = resultats[0].boxes

            if boites.id is not None:  # None quand aucun objet n'est suivi
                # zip : 1er ID avec 1re classe, 2e avec 2e, etc.
                for i, c, cf, (x1, y1, x2, y2) in zip(
                    boites.id.tolist(),
                    boites.cls.tolist(),
                    boites.conf.tolist(),
                    boites.xyxy.tolist(),
                ):
                    lignes.append(
                        {
                            "image": n,
                            "id": int(i),
                            "classe": int(c),
                            "conf": round(cf, 3),
                            "x1": round(x1, 1),
                            "y1": round(y1, 1),
                            "x2": round(x2, 1),
                            "y2": round(y2, 1),
                        }
                    )
                    nb_images_par_id[int(i)] += 1
                    classe_par_id[int(i)] = int(c)
                    premiere_image.setdefault(int(i), n)  # écrit seulement la 1re fois
                    derniere_image[int(i)] = n  # écrasé à chaque image

            if (boites.cls == CLASSE_BALLON).any():
                images_avec_ballon += 1

            writer.write(resultats[0].plot())

            n += 1
            if n % 24 == 0:  # un message par seconde de vidéo
                print(f"{n}/{total} images traitées")
    finally:
        cap.release()
        writer.release()

    duree = time.perf_counter() - debut
    pd.DataFrame(lignes).to_csv(sortie_csv, index=False)
    ids_longs = [
        i for i, k in nb_images_par_id.items() if k >= fps
    ]  # présents au moins 1 s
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
    print()
    print("Les 20 IDs les plus durables :")
    print("   ID  classe   images   apparition -> disparition")
    for i, k in nb_images_par_id.most_common(20):
        nom_classe = "ballon" if classe_par_id[i] == CLASSE_BALLON else "pers."
        t1 = premiere_image[i] / fps
        t2 = derniere_image[i] / fps
        print(f"{i:5d}  {nom_classe:6s}  {k:6d}   {t1:5.1f} s -> {t2:5.1f} s")


if __name__ == "__main__":
    main()
