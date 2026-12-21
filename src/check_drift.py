"""Mesure la DÉRIVE de propagate_homography.py.

On calibre une 2e image à la main (calibrate.py), puis on compare, sur ses repères cliqués :
- la position réglementaire du repère (la vérité, en mètres) ;
- la position donnée par l'homographie PROPAGÉE depuis la 1re calibration.
L'écart moyen, en mètres, est la dérive accumulée entre les deux images.

Utilisation :
    python src/check_drift.py video2_clip.mp4 420     # 420 = image calibrée à la main pour le contrôle
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from calibrate import image_vers_terrain, reperes_terrain

RACINE = Path(__file__).resolve().parent.parent


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    j = int(sys.argv[2]) if len(sys.argv) > 2 else 420
    stem = Path(nom).stem
    chemin_calib = RACINE / "configs" / f"{stem}_calibration_{j:03d}.json"
    chemin_npy = RACINE / "data" / "outputs" / f"{stem}_homographies.npy"
    t = yaml.safe_load((RACINE / "configs" / f"{stem}.yaml").read_text(encoding="utf-8"))["terrain"]

    for chemin in (chemin_calib, chemin_npy):
        if not chemin.exists():
            sys.exit(f"Erreur : {chemin} introuvable.")
    calib = json.loads(chemin_calib.read_text(encoding="utf-8"))
    H_propagee = np.load(chemin_npy)[j]
    reperes = reperes_terrain(t)

    noms = list(calib["points"])
    pixels = np.array([calib["points"][n] for n in noms])
    verite = np.array([reperes[n] for n in noms], dtype=float)
    erreurs = np.linalg.norm(image_vers_terrain(H_propagee, pixels) - verite, axis=1)

    print(f"Image {j} : homographie propagée comparée à {len(noms)} repères cliqués à la main\n")
    for n, e in zip(noms, erreurs):
        print(f"  {n:46s} {e:5.2f} m")
    print(f"\nDérive moyenne : {erreurs.mean():.2f} m"
          f"  (pour comparaison, erreur de la calibration manuelle de cette image :"
          f" {calib['erreur_moyenne_m']:.2f} m)")


if __name__ == "__main__":
    main()
