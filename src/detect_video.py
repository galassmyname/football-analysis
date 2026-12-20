import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

RACINE = Path(__file__).resolve().parent.parent
CLASSES = [0, 32]  # 0 = person, 32 = sports ball (COCO)
TAILLE_ENTREE = 1280  # mesuré : à 640, le ballon disparaît
SEUIL = 0.25  # en dessous, trop de faux positifs


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    entree = RACINE / "data" / "videos" / nom
    sortie = RACINE / "data" / "outputs" / f"{entree.stem}_detect.mp4"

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
    debut = time.perf_counter()
    try:
        while True:
            ok, image = cap.read()
            if not ok:  # plus d'image : fin de la vidéo
                break

            resultats = modele.predict(
                image, imgsz=TAILLE_ENTREE, conf=SEUIL, classes=CLASSES, verbose=False
            )
            writer.write(resultats[0].plot())

            n += 1
            if n % 24 == 0:  # un message par seconde de vidéo
                print(f"{n}/{total} images traitées")
    finally:
        cap.release()
        writer.release()

    duree = time.perf_counter() - debut
    print(f"Terminé : {n} images en {duree:.0f} s ({n / duree:.1f} images/s)")
    print(f"Vidéo annotée : {sortie}")


if __name__ == "__main__":
    main()
