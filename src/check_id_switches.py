"""Repère les changements d'ID probables dans les pistes produites par track_video.py.

Idée : quand un joueur perd son numéro, son ancien ID disparaît et un nouvel ID
apparaît peu de temps après, AU MÊME ENDROIT et avec la MÊME COULEUR de maillot.
Le script cherche ces paires, leur donne un verdict et enregistre, pour chaque
paire, une image côte à côte (ancien ID | nouvel ID) à vérifier à l'œil.

La fonction trouver_paires() est réutilisée par stitch_tracks.py.

Utilisation :
    python src/check_id_switches.py test_clip_1080p.mp4 bytetrack.yaml
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
CLASSE_PERSONNE = 0

ECART_MAX_S = 1.0  # le nouvel ID doit naître au plus 1 s après la mort de l'ancien
MIN_IMAGES = 12  # on ignore les pistes de moins de 0,5 s (bruit)
DIST_MAX = 3.0  # au-delà (en hauteurs de joueur), on ne considère même pas la paire
# Seuils calibrés à la main le 20/12/2026 sur 12 paires vérifiées (10 vrais changements
# d'ID, 1 personne différente, 1 douteux). Petit échantillon : à revalider sur d'autres clips.
DIST_PROCHE = (
    1.5  # vrais changements observés : distance <= 1.22 ; autre personne : 1.66
)
COULEUR_MIN = 0.2  # vrais changements observés : couleur >= 0.26 ; cas douteux : 0.14
HAUTEUR_VIGNETTE = 300


def lire_image(cap, numero):
    """Renvoie l'image n° `numero` de la vidéo, ou None si la lecture échoue."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, numero)
    ok, image = cap.read()
    return image if ok else None


def decouper(image, boite, marge=0.5):
    """Découpe la boîte avec une marge autour (pour voir le contexte)."""
    x1, y1, x2, y2 = boite
    l, h = x2 - x1, y2 - y1
    H, W = image.shape[:2]
    xa, ya = max(0, int(x1 - marge * l)), max(0, int(y1 - marge * h))
    xb, yb = min(W, int(x2 + marge * l)), min(H, int(y2 + marge * h))
    return image[ya:yb, xa:xb]


def histogramme_maillot(image, boite):
    """Histogramme teinte/saturation du torse (de 20 % à 60 % de la hauteur de la boîte)."""
    x1, y1, x2, y2 = (int(v) for v in boite)
    h = y2 - y1
    torse = image[max(0, y1 + int(0.2 * h)) : y1 + int(0.6 * h), max(0, x1) : x2]
    if torse.size == 0:
        return None
    hsv = cv2.cvtColor(torse, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def vignette(image, texte):
    """Redimensionne à une hauteur fixe et écrit un texte en haut."""
    echelle = HAUTEUR_VIGNETTE / image.shape[0]
    v = cv2.resize(image, (max(1, int(image.shape[1] * echelle)), HAUTEUR_VIGNETTE))
    largeur_min = 240  # place pour le texte si la vignette est étroite
    v = cv2.copyMakeBorder(
        v,
        40,
        0,
        0,
        max(10, largeur_min - v.shape[1]),
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    cv2.putText(v, texte, (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return v


def trouver_paires(df, cap, fps):
    """Renvoie (paires, nb_pistes). Chaque paire est un dictionnaire avec
    ancien, nouveau, fin_ancien, debut_nouveau, distance, couleur, verdict, boîtes et images.
    """
    ecart_max = int(ECART_MAX_S * fps)

    # 1. Une ligne par ID : première et dernière apparition
    pers = df[df["classe"] == CLASSE_PERSONNE].sort_values("image")
    pistes = pers.groupby("id").agg(
        debut=("image", "first"), fin=("image", "last"), nb=("image", "size")
    )
    pistes = pistes[pistes["nb"] >= MIN_IMAGES]
    premiere = pers.groupby("id").first()  # boîte de naissance de chaque ID
    derniere = pers.groupby("id").last()  # boîte de disparition de chaque ID
    image_finale = pers["image"].max()
    colonnes = ["x1", "y1", "x2", "y2"]

    # 2. Paires candidates : A meurt, B naît peu après, pas trop loin
    candidats = []
    for a, pa in pistes.iterrows():
        if pa["fin"] >= image_finale:  # A est vivant jusqu'à la fin : pas de successeur
            continue
        ba = derniere.loc[a, colonnes].to_numpy(dtype=float)
        hauteur_a = ba[3] - ba[1]
        centre_a = np.array([(ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2])
        for b, pb in pistes.iterrows():
            if not 0 < pb["debut"] - pa["fin"] <= ecart_max:
                continue
            bb = premiere.loc[b, colonnes].to_numpy(dtype=float)
            centre_b = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
            # Distance exprimée en « hauteurs de joueur » : indépendante du zoom
            dist = np.linalg.norm(centre_a - centre_b) / max(hauteur_a, 1)
            if dist <= DIST_MAX:
                candidats.append(
                    (dist, int(a), int(b), int(pa["fin"]), int(pb["debut"]), ba, bb)
                )

    # 3. Chaque ID ne sert qu'une fois : on garde d'abord les paires les plus proches
    candidats.sort(key=lambda c: c[0])
    utilises_a, utilises_b, retenus = set(), set(), []
    for c in candidats:
        if c[1] not in utilises_a and c[2] not in utilises_b:
            retenus.append(c)
            utilises_a.add(c[1])
            utilises_b.add(c[2])

    # 4. Couleur du maillot et verdict
    paires = []
    for dist, a, b, fin_a, debut_b, ba, bb in sorted(retenus, key=lambda c: c[3]):
        img_a, img_b = lire_image(cap, fin_a), lire_image(cap, debut_b)
        if img_a is None or img_b is None:
            continue
        ha, hb = histogramme_maillot(img_a, ba), histogramme_maillot(img_b, bb)
        couleur = (
            cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL)
            if ha is not None and hb is not None
            else 0.0
        )
        meme = dist <= DIST_PROCHE and couleur >= COULEUR_MIN
        paires.append(
            {
                "ancien": a,
                "nouveau": b,
                "fin_ancien": fin_a,
                "debut_nouveau": debut_b,
                "distance": dist,
                "couleur": couleur,
                "verdict": "C probable" if meme else "à vérifier",
                "boite_ancien": ba,
                "boite_nouveau": bb,
                "image_ancien": img_a,
                "image_nouveau": img_b,
            }
        )
    return paires, len(pistes)


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    video = RACINE / "data" / "videos" / nom
    stem = f"{Path(nom).stem}_{Path(tracker).stem}"
    chemin_csv = RACINE / "data" / "outputs" / f"{stem}.csv"
    dossier = RACINE / "data" / "outputs" / f"{stem}_id_switches"

    if not chemin_csv.exists():
        sys.exit(f"Erreur : {chemin_csv} introuvable. Lance d'abord track_video.py.")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    try:
        paires, nb_pistes = trouver_paires(pd.read_csv(chemin_csv), cap, fps)
    finally:
        cap.release()

    if not paires:
        print("Aucune paire suspecte trouvée.")
        return

    dossier.mkdir(parents=True, exist_ok=True)
    print(f"{len(paires)} paire(s) suspecte(s) sur {nb_pistes} pistes de personnes :\n")
    print(
        " ancien -> nouveau   disparition   apparition   distance   couleur   verdict"
    )
    for p in paires:
        a, b = p["ancien"], p["nouveau"]
        gauche = vignette(
            decouper(p["image_ancien"], p["boite_ancien"]),
            f"ID {a}  ({p['fin_ancien'] / fps:.1f} s)",
        )
        droite = vignette(
            decouper(p["image_nouveau"], p["boite_nouveau"]),
            f"ID {b}  ({p['debut_nouveau'] / fps:.1f} s)",
        )
        cv2.imwrite(str(dossier / f"{a}_vers_{b}.jpg"), np.hstack([gauche, droite]))
        print(
            f"{a:7d} -> {b:<7d}   {p['fin_ancien'] / fps:6.1f} s     {p['debut_nouveau'] / fps:6.1f} s"
            f"     {p['distance']:5.2f}      {p['couleur']:5.2f}    {p['verdict']}"
        )

    nb_c = sum(p["verdict"] == "C probable" for p in paires)
    print(f"\nRésumé : {nb_c} C probable(s), {len(paires) - nb_c} à vérifier")
    print(f"Images côte à côte : {dossier}")
    print(
        "Rappel : le verdict est un indice automatique. Les images servent à confirmer."
    )


if __name__ == "__main__":
    main()
