"""Phase 5.3 : propager la calibration d'UNE image à TOUTES les images de la vidéo.

Problème : le drone bouge, donc l'homographie de l'image calibrée (H_k) n'est valable que pour elle.
Idée :
1. Entre deux images consécutives, on estime le mouvement de la caméra : on suit des points
   du TERRAIN (lignes, texture de la pelouse) avec le flux optique de Lucas-Kanade.
   On ignore les joueurs (ils bougent tout seuls) et tout ce qui n'est pas la pelouse
   (tribunes, murs : ils ne sont pas dans le plan du terrain).
2. Ce mouvement est lui-même une homographie M (image t -> image t+1), estimée avec RANSAC
   qui écarte les points aberrants.
3. On enchaîne : H_(k+1) = H_k @ inverse(M_k),  H_(k-1) = H_k @ M_(k-1), etc.
   Défaut connu : les petites erreurs s'ADDITIONNENT (dérive). On la mesure avec une 2e calibration.

Entrées  : configs/<video>_calibration_<k>.json        (produit par calibrate.py)
           data/outputs/<video>_<tracker>_stitched.csv  (facultatif : pour masquer les joueurs)
Sorties  : data/outputs/<video>_homographies.npy        (une matrice 3x3 par image)
           data/outputs/<video>_homographies/lignes_<n>.jpg  (contrôle toutes les 60 images)
           data/outputs/<video>_lignes.mp4               (vidéo de contrôle : lignes redessinées)

Utilisation :
    python src/propagate_homography.py video2_clip.mp4 270
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from calibrate import dessiner_lignes_sur_image
from filter_pitch import ECHELLE, masque_terrain

RACINE = Path(__file__).resolve().parent.parent
MAX_POINTS = 800          # points suivis par image
MIN_INLIERS = 30          # en dessous, l'estimation du mouvement n'est pas fiable
SEUIL_RANSAC = 2.0        # pixels (demi-résolution)
EROSION_BORD = 15         # on s'éloigne du bord du terrain (panneaux, murs)
CONTROLE_TOUS_LES = 60


def masque_points(image, boites):
    """Où chercher des points : sur la pelouse, loin des bords, hors des joueurs (demi-résolution)."""
    m = masque_terrain(image)
    m = cv2.erode(m, np.ones((EROSION_BORD, EROSION_BORD), np.uint8))
    for x1, y1, x2, y2 in boites:
        # On agrandit un peu la boîte : ombres, bras, flou de mouvement
        cv2.rectangle(m, (int(x1 * ECHELLE) - 5, int(y1 * ECHELLE) - 5),
                      (int(x2 * ECHELLE) + 5, int(y2 * ECHELLE) + 5), 0, -1)
    return m


def mouvement(gris_a, gris_b, masque_a):
    """Homographie M (demi-résolution) qui envoie les points de l'image a sur l'image b."""
    pts_a = cv2.goodFeaturesToTrack(gris_a, MAX_POINTS, 0.01, 8, mask=masque_a)
    if pts_a is None or len(pts_a) < MIN_INLIERS:
        return None, 0
    pts_b, statut, _ = cv2.calcOpticalFlowPyrLK(gris_a, gris_b, pts_a, None,
                                                winSize=(21, 21), maxLevel=3)
    ok = statut.ravel() == 1
    if ok.sum() < MIN_INLIERS:
        return None, int(ok.sum())
    M, inliers = cv2.findHomography(pts_a[ok], pts_b[ok], cv2.RANSAC, SEUIL_RANSAC)
    nb = int(inliers.sum()) if inliers is not None else 0
    return (M if nb >= MIN_INLIERS else None), nb


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 270
    tracker = sys.argv[3] if len(sys.argv) > 3 else "bytetrack.yaml"
    stem = Path(nom).stem
    video = RACINE / "data" / "videos" / nom
    chemin_calib = RACINE / "configs" / f"{stem}_calibration_{k:03d}.json"
    chemin_config = RACINE / "configs" / f"{stem}.yaml"
    chemin_csv = RACINE / "data" / "outputs" / f"{stem}_{Path(tracker).stem}_stitched.csv"
    sortie_npy = RACINE / "data" / "outputs" / f"{stem}_homographies.npy"
    dossier = RACINE / "data" / "outputs" / f"{stem}_homographies"
    sortie_video = RACINE / "data" / "outputs" / f"{stem}_lignes.mp4"

    if not chemin_calib.exists():
        sys.exit(f"Erreur : {chemin_calib} introuvable. Lance d'abord calibrate.py sur l'image {k}.")
    H_k = np.array(json.loads(chemin_calib.read_text(encoding="utf-8"))["H_image_vers_terrain"])
    t = yaml.safe_load(chemin_config.read_text(encoding="utf-8"))["terrain"]

    boites = {}
    if chemin_csv.exists():
        df = pd.read_csv(chemin_csv)
        for n, g in df.groupby("image"):
            boites[int(n)] = g[["x1", "y1", "x2", "y2"]].to_numpy()
    else:
        print("(Pas de CSV de pistes : les joueurs ne seront pas masqués.)")

    # 1. Lecture : on garde chaque image en gris demi-résolution + son masque (peu de mémoire)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    gris, masques = [], []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        petite = cv2.resize(image, None, fx=ECHELLE, fy=ECHELLE)
        gris.append(cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY))
        masques.append(masque_points(image, boites.get(len(masques), [])))
    cap.release()
    n_images = len(gris)
    if not 0 <= k < n_images:
        sys.exit(f"Erreur : image {k} hors de la vidéo ({n_images} images).")
    print(f"{n_images} images lues. Estimation du mouvement de la caméra...")

    # 2. Mouvement entre chaque paire d'images consécutives (t -> t+1)
    S = np.diag([ECHELLE, ECHELLE, 1.0])            # pleine résolution -> demi-résolution
    S_inv = np.linalg.inv(S)
    M = [None] * (n_images - 1)
    inliers = np.zeros(n_images - 1, dtype=int)
    echecs = 0
    for i in range(n_images - 1):
        m_demi, inliers[i] = mouvement(gris[i], gris[i + 1], masques[i])
        if m_demi is None:
            echecs += 1
            M[i] = np.eye(3)                         # faute de mieux : « la caméra n'a pas bougé »
        else:
            M[i] = S_inv @ m_demi @ S                # on revient en pleine résolution
        if (i + 1) % 90 == 0:
            print(f"  {i + 1}/{n_images - 1} mouvements estimés")

    # 3. Enchaînement à partir de l'image calibrée, dans les deux sens
    H = [None] * n_images
    H[k] = H_k
    for i in range(k, n_images - 1):                 # vers l'avant
        H[i + 1] = H[i] @ np.linalg.inv(M[i])
    for i in range(k - 1, -1, -1):                   # vers l'arrière
        H[i] = H[i + 1] @ M[i]
    H = np.array([h / h[2, 2] for h in H])           # normalisation (H est définie à un facteur près)
    np.save(sortie_npy, H)

    # 4. Contrôles : lignes redessinées sur quelques images + vidéo complète
    dossier.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    taille = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(sortie_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, taille)
    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            controle = dessiner_lignes_sur_image(image, H[n], t)
            cv2.putText(controle, f"image {n}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            writer.write(controle)
            if n % CONTROLE_TOUS_LES == 0 or n == k:
                cv2.imwrite(str(dossier / f"lignes_{n:03d}.jpg"), controle)
            n += 1
    finally:
        cap.release()
        writer.release()

    print(f"\nMouvements estimés : {n_images - 1 - echecs}/{n_images - 1}"
          f"  (échecs remplacés par « pas de mouvement » : {echecs})")
    print(f"Points fiables par mouvement : médiane {int(np.median(inliers))}, minimum {inliers.min()}")
    print(f"Homographies : {sortie_npy}")
    print(f"Contrôles    : {dossier}  et vidéo {sortie_video}")
    print("Pour mesurer la dérive : calibre une 2e image à la main, puis lance check_drift.py.")


if __name__ == "__main__":
    main()
