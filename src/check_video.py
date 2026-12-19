import sys
from pathlib import Path

import cv2

# 1. Nom du fichier : argument s'il existe, sinon valeur par défaut
nom_fichier = sys.argv[1] if len(sys.argv) > 1 else "test_clip.mp4"

# 2. Chemin complet, construit une seule fois (le script est dans src/)
racine = Path(__file__).resolve().parent.parent
chemin_video = racine / "data" / "videos" / nom_fichier

# 3. Ouverture de la vidéo
cap = cv2.VideoCapture(str(chemin_video))

try:
    # 4. OpenCV ne lève pas d'exception en cas d'échec : on teste nous-mêmes
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {chemin_video}")

    # 5. Lecture des propriétés (une seule fois, pas besoin de boucle)
    largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    nb_images = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 6. Durée = nombre d'images / images par seconde
    duree = nb_images / fps if fps > 0 else 0

    # 7. Affichage
    print(f"Fichier    : {chemin_video.name}")
    print(f"Résolution : {largeur} x {hauteur}")
    print(f"FPS        : {fps:.2f}")
    print(f"Images     : {nb_images}")
    print(f"Durée      : {duree:.1f} secondes")
finally:
    # 8. Toujours exécuté, même après sys.exit ou une erreur
    cap.release()
