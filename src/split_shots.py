"""Phase 8.4 : découper un match TV en PLANS, et garder seulement les plans LARGES.

Problème : une retransmission TV n'est pas une caméra fixe. Elle enchaîne :
  - des plans larges (on voit le terrain et les joueurs : c'est ce qu'on veut analyser) ;
  - des gros plans (visage d'un joueur, entraîneur, public), des ralentis, des pubs.
Sur un gros plan, YOLO verrait 1 joueur énorme, et l'homographie n'aurait aucun sens.
Et si le tracking continuait à travers une coupure, le joueur 12 du plan A deviendrait
n'importe qui du plan B : fausses vitesses énormes, fausses distances.

Méthode :
1. COUPURE, deux indices (il suffit d'un des deux) :
   a) les COULEURS changent d'un coup : on compare les histogrammes (combien de pixels de chaque
      teinte / saturation) de deux images consécutives : distance de Bhattacharyya > seuil_coupure.
      Ça attrape : plan large -> gros plan, -> public, -> pub.
   b) l'image SAUTE : on suit 200 points d'une image à l'autre (flux optique, comme en Phase 5).
      Coupure si moins de la moitié des points sont retrouvés de façon cohérente (suivi_min),
      ou si les points bougent d'un coup beaucoup plus que d'habitude
      (> saut_pixels ET > saut_relatif x le déplacement habituel des 25 images d'avant).
      Indispensable pour le cas le plus fréquent : caméra large 1 -> caméra large 2. Les deux montrent
      la même pelouse : mêmes couleurs, donc l'indice a) ne voit rien ! Mais l'image « saute ».
      Le « x le déplacement habituel » évite de couper pendant un mouvement de caméra rapide mais régulier.
2. TYPE DE PLAN : sur quelques images du plan, on mesure la part de l'image couverte par
   la pelouse (masque de filter_pitch.py). Plan large = beaucoup de pelouse visible.
   Un gros plan montre surtout un joueur, du public ou un panneau : peu de pelouse.

Entrée  : data/videos/<video>
Sorties : data/outputs/<video>_plans.csv   (un plan par ligne : début, fin, part de pelouse, type)
          data/outputs/<video>_plans.jpg   (planche : 1re image de chaque plan, avec son type)
Les scripts suivants (track_video, auto_calibrate, stitch_tracks) lisent ce CSV s'il existe :
ils ignorent les plans « autre » et ne relient jamais deux plans entre eux.

Réglages (facultatifs) dans configs/<video>.yaml :
    plans:
      seuil_coupure: 0.45     # couleurs : plus haut = moins de coupures détectées
      suivi_min: 0.5          # part minimale de points bien suivis d'une image à l'autre
      saut_pixels: 8.0        # déplacement minimal (pixels, image de 320 de large) pour une coupure
      saut_relatif: 4.0       # combien de fois plus que le déplacement habituel
      pelouse_min: 0.40       # part de pelouse minimale pour un plan large
      duree_min_s: 1.0        # plus court : ignoré (trop court pour mesurer une vitesse)
      micro_plan_s: 0.3       # une suite de plans plus courts que ça = un seul plan (gros plan agité)

Utilisation :
    python src/split_shots.py match.mp4
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from filter_pitch import masque_terrain

RACINE = Path(__file__).resolve().parent.parent
PAR_DEFAUT = {
    "seuil_coupure": 0.45,
    "suivi_min": 0.5,
    "saut_pixels": 8.0,
    "saut_relatif": 4.0,
    "pelouse_min": 0.40,
    "duree_min_s": 1.0,
    "micro_plan_s": 0.3,
}
FENETRE_MEDIANE = 25  # images utilisées pour connaître le mouvement « normal » du plan
PETITE_LARGEUR = (
    320  # on compare des images réduites : bien assez pour des histogrammes
)
ECHANTILLONS_PAR_PLAN = 5  # images utilisées pour mesurer la pelouse d'un plan
PLANCHE_MAX = 60  # nombre maximal de vignettes dans la planche de contrôle


def histogramme(image):
    """Histogramme teinte x saturation (30 x 32 cases), normalisé."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def suivi(gris_a, gris_b):
    """Part des points de a retrouvés de façon cohérente dans b, et leur déplacement médian (pixels)."""
    pts = cv2.goodFeaturesToTrack(gris_a, 200, 0.01, 5)
    if pts is None or len(pts) < 10:
        return 1.0, 0.0  # image sans texture (noir, fondu) : on ne juge pas ici
    suivis, ok, _ = cv2.calcOpticalFlowPyrLK(
        gris_a, gris_b, pts, None, winSize=(21, 21), maxLevel=3
    )
    ok = ok.ravel() == 1
    if ok.sum() < 8:
        return 0.0, 0.0
    _, masque = cv2.findHomography(pts[ok], suivis[ok], cv2.RANSAC, 2.0)
    if masque is None:
        return 0.0, 0.0
    bons = masque.ravel() == 1
    deplacement = float(
        np.median(np.linalg.norm((suivis[ok] - pts[ok]).reshape(-1, 2)[bons], axis=1))
    )
    return bons.sum() / len(pts), deplacement


def lire_plans(stem):
    """Pour les autres scripts : renvoie le tableau des plans, ou None si split_shots n'a pas tourné."""
    chemin = RACINE / "data" / "outputs" / f"{stem}_plans.csv"
    return pd.read_csv(chemin) if chemin.exists() else None


def plan_par_image(plans, n_images):
    """Deux tableaux d'une case par image : numéro du plan, et « est-ce un plan large ? ».
    Sans fichier de plans : toute la vidéo = un seul plan large (comportement d'avant).
    """
    numero = np.zeros(n_images, dtype=int)
    large = np.ones(n_images, dtype=bool)
    if plans is None:
        return numero, large
    large[:] = False
    for p in plans.itertuples():
        numero[p.debut : p.fin + 1] = p.plan
        large[p.debut : p.fin + 1] = p.type == "large"
    return numero, large


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "match.mp4"
    stem = Path(nom).stem
    video = RACINE / "data" / "videos" / nom
    sorties = RACINE / "data" / "outputs"
    chemin_config = RACINE / "configs" / f"{stem}.yaml"
    config = (
        yaml.safe_load(chemin_config.read_text(encoding="utf-8"))
        if chemin_config.exists()
        else {}
    )
    reglages = {**PAR_DEFAUT, **((config or {}).get("plans") or {})}

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{total} images ({total / fps / 60:.1f} min). Recherche des coupures...")

    # 1. Coupures : un seul passage, images réduites
    distances, parts_suivies, deplacements, avant, gris_avant, n = (
        [],
        [],
        [],
        None,
        None,
        0,
    )
    while True:
        ok, image = cap.read()
        if not ok:
            break
        petite = cv2.resize(
            image,
            (PETITE_LARGEUR, int(image.shape[0] * PETITE_LARGEUR / image.shape[1])),
        )
        h = histogramme(petite)
        distances.append(
            0.0
            if avant is None
            else cv2.compareHist(avant, h, cv2.HISTCMP_BHATTACHARYYA)
        )
        gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)
        part, dep = (1.0, 0.0) if gris_avant is None else suivi(gris_avant, gris)
        parts_suivies.append(part)
        deplacements.append(dep)
        avant, gris_avant = h, gris
        n += 1
        if n % 5000 == 0:
            print(f"  {n}/{total} images")
    n_images = n
    distances, parts_suivies, deplacements = map(
        np.array, (distances, parts_suivies, deplacements)
    )
    debuts = [0]
    for i in range(1, n_images):
        recent = deplacements[max(debuts[-1] + 1, i - FENETRE_MEDIANE) : i]
        habituel = float(np.median(recent)) if len(recent) else 0.0
        couleurs = distances[i] > reglages["seuil_coupure"]
        perdu = parts_suivies[i] < reglages["suivi_min"]
        saut = deplacements[i] > reglages["saut_pixels"] and deplacements[i] > reglages[
            "saut_relatif"
        ] * max(habituel, 1.0)
        if couleurs or perdu or saut:
            debuts.append(i)
    # Fusion des rafales de micro-plans : sur un gros plan qui bouge (joueur suivi de près, fond flou),
    # le suivi des points échoue à CHAQUE image -> des centaines de « plans » d'une image (vu au 1er test TV).
    # Une suite de plans tous plus courts que micro_plan_s = UN seul plan agité.
    duree_min_images = max(2, int(reglages["micro_plan_s"] * fps))
    fusionnes = [debuts[0]]
    bornes = debuts + [n_images]
    for k in range(1, len(debuts)):
        precedent_court = bornes[k] - bornes[k - 1] < duree_min_images
        courant_court = bornes[k + 1] - bornes[k] < duree_min_images
        if not (precedent_court and courant_court):
            fusionnes.append(debuts[k])
    debuts = fusionnes
    fins = [d - 1 for d in debuts[1:]] + [n_images - 1]

    # 2. Part de pelouse de chaque plan, sur quelques images réparties dans le plan
    lignes, vignettes = [], []
    for k, (d, f) in enumerate(zip(debuts, fins)):
        parts = []
        for i in np.linspace(d, f, min(ECHANTILLONS_PAR_PLAN, f - d + 1)).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, image = cap.read()
            if ok:
                parts.append(float((masque_terrain(image) > 0).mean()))
                if i == d and len(vignettes) < PLANCHE_MAX:
                    vignettes.append((k, image))
        pelouse = float(np.median(parts)) if parts else 0.0
        duree = (f - d + 1) / fps
        large = pelouse >= reglages["pelouse_min"] and duree >= reglages["duree_min_s"]
        lignes.append(
            {
                "plan": k,
                "debut": d,
                "fin": f,
                "debut_s": round(d / fps, 2),
                "duree_s": round(duree, 2),
                "pelouse": round(pelouse, 2),
                "type": "large" if large else "autre",
            }
        )
    cap.release()
    plans = pd.DataFrame(lignes)
    sorties.mkdir(parents=True, exist_ok=True)
    plans.to_csv(sorties / f"{stem}_plans.csv", index=False)

    # 3. Planche de contrôle : vert = plan large gardé, rouge = ignoré
    types = dict(zip(plans["plan"], plans["type"]))
    cases = []
    for k, image in vignettes:
        v = cv2.resize(image, (320, 180))
        couleur = (0, 200, 0) if types[k] == "large" else (0, 0, 255)
        cv2.rectangle(v, (0, 0), (319, 179), couleur, 6)
        p = plans.iloc[k]
        cv2.putText(
            v,
            f"plan {k}  {p['debut_s']:.0f}s  {p['type']}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            v,
            f"pelouse {p['pelouse']:.2f}",
            (8, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cases.append(v)
    if cases:
        while len(cases) % 6:
            cases.append(np.zeros_like(cases[0]))
        planche = np.vstack(
            [np.hstack(cases[i : i + 6]) for i in range(0, len(cases), 6)]
        )
        cv2.imwrite(str(sorties / f"{stem}_plans.jpg"), planche)

    # 4. Bilan
    larges = plans[plans["type"] == "large"]
    print(
        f"\nPlans trouvés : {len(plans)}  (coupure si distance > {reglages['seuil_coupure']})"
    )
    print(
        f"  plans larges gardés : {len(larges)}, soit {larges['duree_s'].sum() / 60:.1f} min "
        f"sur {n_images / fps / 60:.1f} ({100 * larges['duree_s'].sum() * fps / n_images:.0f} %)"
    )
    print(f"  autres (gros plans, ralentis, public...) : {len(plans) - len(larges)}")
    print(f"\nPlans : {sorties / f'{stem}_plans.csv'}")
    print(
        f"Contrôle : {sorties / f'{stem}_plans.jpg'}  (vert = gardé, rouge = ignoré ; "
        f"{min(len(plans), PLANCHE_MAX)} premiers plans)"
    )
    print(
        "Regarde la planche : si un gros plan est en vert, monte pelouse_min dans la config ;"
    )
    print("si une coupure est ratée (2 plans dans une vignette), baisse seuil_coupure.")


if __name__ == "__main__":
    main()
