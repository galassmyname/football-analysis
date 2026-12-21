"""Planche-contact : une image qui montre une miniature toutes les N images de la vidéo,
avec le NUMÉRO de chaque image écrit dessus (pratique pour choisir une image à calibrer).

Utilisation :
    python src/planche.py video2_clip.mp4          # une miniature toutes les 15 images
    python src/planche.py video2_clip.mp4 30       # une miniature toutes les 30 images
"""

import sys
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
LARGEUR_MINIATURE = 480
PAR_LIGNE = 5


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    pas = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    video = RACINE / "data" / "videos" / nom
    sortie = RACINE / "data" / "outputs" / f"{Path(nom).stem}_planche.jpg"

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")

    miniatures, n = [], 0
    try:
        while True:
            ok, image = (
                cap.read()
            )  # on lit tout dans l'ordre : plus fiable que de sauter
            if not ok:
                break
            if n % pas == 0:
                h = int(image.shape[0] * LARGEUR_MINIATURE / image.shape[1])
                mini = cv2.resize(image, (LARGEUR_MINIATURE, h))
                cv2.rectangle(mini, (0, 0), (110, 40), (0, 0, 0), -1)
                cv2.putText(
                    mini,
                    str(n),
                    (8, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                )
                miniatures.append(mini)
            n += 1
    finally:
        cap.release()

    if not miniatures:
        sys.exit("Erreur : aucune image lue.")
    while len(miniatures) % PAR_LIGNE:  # compléter la dernière ligne avec du noir
        miniatures.append(np.zeros_like(miniatures[0]))
    lignes = [
        np.hstack(miniatures[i : i + PAR_LIGNE])
        for i in range(0, len(miniatures), PAR_LIGNE)
    ]
    cv2.imwrite(str(sortie), np.vstack(lignes), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(miniatures)} miniatures (1 toutes les {pas} images) : {sortie}")


if __name__ == "__main__":
    main()
