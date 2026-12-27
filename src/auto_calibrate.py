"""Phase 8.2 : calibration AUTOMATIQUE de chaque image, avec le modèle de points clés du terrain.

Avant (Phase 5) : tu cliquais 4+ repères sur UNE image, puis le flux optique propageait.
Maintenant : le modèle (YOLO pose réentraîné sur Colab) trouve TOUT SEUL jusqu'à 32 repères
du terrain sur chaque image. On n'a plus rien à cliquer, et la dérive disparaît car on
« recale » la caméra très souvent.

Pour chaque image :
1. Le modèle renvoie 32 points (pixels) + une confiance par point. On garde ceux > 0,5.
2. Chaque numéro de point correspond à un repère RÉGLEMENTAIRE du terrain (mètres) :
   voir reperes_terrain_complet() dans calibrate.py.
3. findHomography + RANSAC calcule H (pixels -> mètres) et écarte les points faux.
4. Contrôle qualité « on cache un point et on le devine avec les autres » (validation croisée) :
   si l'erreur médiane dépasse erreur_max_m, l'image est rejetée.
   Ça attrape aussi le cas piège : 4 points presque alignés (ligne médiane seule) = H instable.
5. Images sans calibration fiable : on comble avec le flux optique (Phase 5) depuis la plus
   proche image calibrée. Images calibrées : on moyenne avec leurs voisines (±0,5 s)
   pour enlever le tremblement d'une image à l'autre (sinon : fausses vitesses).

Entrées  : la vidéo, models/terrain_keypoints.pt (téléchargé depuis Colab)
           configs/<video>.yaml (créé si absent, modèle « terrain_complet » 105 x 68 m)
           data/outputs/<video>_<tracker>_stitched.csv (facultatif : masque les joueurs)
Sorties  : data/outputs/<video>_homographies.npy          (MÊME format qu'avant : la suite ne change pas)
           data/outputs/<video>_calibration_auto.csv      (qualité, image par image)
           data/outputs/<video>_calibration_auto/lignes_<n>.jpg   (contrôle visuel)
           data/outputs/<video>_lignes.mp4                (si la vidéo fait moins de 5 min)

Utilisation :
    python src/auto_calibrate.py match_clip.mp4
    python src/auto_calibrate.py match_clip.mp4 models/terrain_keypoints.pt bytetrack.yaml
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from calibrate import (
    CONFIGS_PAR_DEFAUT,
    dessiner_lignes_sur_image,
    lire_config,
    reperes_terrain,
)
from filter_pitch import ECHELLE
from propagate_homography import masque_points, mouvement
from split_shots import lire_plans, plan_par_image

RACINE = Path(__file__).resolve().parent.parent

# Réglages par défaut. On peut les changer vidéo par vidéo dans configs/<video>.yaml :
#   calibration_auto:
#     conf_point: 0.5
PAR_DEFAUT = {
    "conf_point": 0.5,  # confiance minimale d'un point clé (même seuil que Roboflow)
    "erreur_max_m": 1.5,  # au-delà, la calibration de l'image est rejetée
    "pas_images": 1,  # 1 = modèle sur chaque image ; 5 = une image sur 5 (5x plus rapide)
    "lissage_s": 0.5,  # on moyenne les calibrations voisines sur ±0,5 s
    "saut_max_m": 2.0,  # une calibration qui « saute » de plus que ça par rapport à ses voisines = fausse
    "propagation_max_s": 3.0,  # au-delà, une image comblée par le flux optique est marquée peu fiable
}
MIN_POINTS = (
    4  # une homographie a 8 inconnues : il faut au moins 4 points (2 équations chacun)
)
MIN_HORS_DROITE = 3  # points qui ne sont PAS sur la même droite que les autres
TOLERANCE_DROITE_M = 1.0
CONTROLE_TOUS_LES = 60
VIDEO_CONTROLE_MAX_S = (
    300  # vidéo de contrôle seulement si la vidéo dure moins de 5 min
)


# ---------------------------------------------------------------- 1. Une image -> une homographie
def points_hors_droite(terrain):
    """Combien de points restent quand on enlève la droite qui en contient le plus ?

    Exemple : ligne médiane (4 points alignés) + 2 points du rond central -> 2.
    Avec si peu de points hors de la droite, H « bascule » facilement : on refuse.
    """
    n = len(terrain)
    meilleur = 2
    for i in range(n):
        for j in range(i + 1, n):
            d = terrain[j] - terrain[i]
            norme = np.linalg.norm(d)
            if norme < 1e-6:
                continue
            # distance de chaque point à la droite (i, j) : produit vectoriel / longueur
            dist = (
                np.abs(
                    d[0] * (terrain[:, 1] - terrain[i, 1])
                    - d[1] * (terrain[:, 0] - terrain[i, 0])
                )
                / norme
            )
            meilleur = max(meilleur, int((dist < TOLERANCE_DROITE_M).sum()))
    return n - meilleur


def erreur_validation_croisee(pixels, terrain):
    """On cache chaque point à tour de rôle, on calcule H avec les autres, et on mesure
    à quelle distance (en mètres) H place le point caché. Renvoie la médiane.

    Pourquoi pas simplement l'erreur sur les points utilisés ? Parce qu'avec 4 points, H passe
    EXACTEMENT par eux : erreur 0, même si H est fausse partout ailleurs.
    """
    if len(pixels) < MIN_POINTS + 1:
        return np.inf  # impossible de cacher un point : on ne sait pas juger
    erreurs = []
    for k in range(len(pixels)):
        garde = np.arange(len(pixels)) != k
        H, _ = cv2.findHomography(pixels[garde], terrain[garde], 0)
        if H is None:
            return np.inf
        devine = cv2.perspectiveTransform(
            pixels[k : k + 1].reshape(1, 1, 2), H
        ).reshape(2)
        erreurs.append(np.linalg.norm(devine - terrain[k]))
    return float(np.median(erreurs))


def homographie_depuis_points(xy, conf, positions, reglages):
    """xy : (32, 2) pixels ; conf : (32,) ; positions : (32, 2) mètres.

    Renvoie (H ou None, infos). infos explique pourquoi une image est refusée.
    """
    infos = {"points_detectes": 0, "points_gardes": 0, "erreur_m": np.nan, "refus": ""}
    ok = (conf >= reglages["conf_point"]) & (xy[:, 0] > 0) & (xy[:, 1] > 0)
    infos["points_detectes"] = int(ok.sum())
    if ok.sum() < MIN_POINTS:
        infos["refus"] = "trop peu de points"
        return None, infos
    pixels = xy[ok].astype(np.float32)
    terrain = positions[ok].astype(np.float32)

    # RANSAC : écarte les points mal placés par le modèle (seuil en mètres, car H donne des mètres)
    H, masque = cv2.findHomography(
        pixels, terrain, cv2.RANSAC, reglages["erreur_max_m"]
    )
    if H is None:
        infos["refus"] = "homographie impossible"
        return None, infos
    bons = masque.ravel().astype(bool)
    pixels, terrain = pixels[bons], terrain[bons]
    infos["points_gardes"] = int(bons.sum())
    if bons.sum() < MIN_POINTS:
        infos["refus"] = "trop peu de points cohérents"
        return None, infos
    if points_hors_droite(terrain) < MIN_HORS_DROITE:
        infos["refus"] = "points presque alignés"
        return None, infos
    infos["erreur_m"] = erreur_validation_croisee(pixels, terrain)
    if not infos["erreur_m"] <= reglages["erreur_max_m"]:
        infos["refus"] = "erreur trop grande"
        return None, infos
    H, _ = cv2.findHomography(
        pixels, terrain, 0
    )  # calcul final avec tous les bons points
    return H / H[2, 2], infos


TAILLE_MODELE = 640  # taille des images d'entraînement du modèle de terrain (640 x 640)


def detecter_points(modele, image):
    """Lance le modèle de points clés. Renvoie (xy (K,2), conf (K,)) du terrain le plus sûr, ou None.

    IMPORTANT : les images d'entraînement Roboflow ont été ÉTIRÉES en carré 640 x 640 (une image 16:9
    écrasée en largeur : les joueurs y paraissent maigres). Si on donne au modèle l'image normale,
    Ultralytics la met dans un carré SANS l'étirer (bandes grises) : le modèle voit un terrain aux
    proportions qu'il n'a jamais vues, et il renvoie des points « moyens », presque les mêmes sur
    toutes les images (constaté sur le 1er test TV). Donc on étire comme à l'entraînement, puis on
    remet les points à l'échelle de l'image d'origine.
    """
    h, w = image.shape[:2]
    carre = cv2.resize(image, (TAILLE_MODELE, TAILLE_MODELE))
    r = modele.predict(carre, imgsz=TAILLE_MODELE, conf=0.25, verbose=False)[0]
    if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
        return None
    i = int(r.boxes.conf.argmax())  # normalement un seul « terrain » par image
    xy = r.keypoints.xy[i].cpu().numpy().copy()  # pixels du carré 640 x 640...
    xy[:, 0] *= w / TAILLE_MODELE  # ... remis en pixels de l'image d'origine
    xy[:, 1] *= h / TAILLE_MODELE
    conf = (
        r.keypoints.conf[i].cpu().numpy()
        if r.keypoints.conf is not None
        else np.ones(len(xy), dtype=np.float32)
    )
    return xy, conf


# ---------------------------------------------------------------- 2. Toute la vidéo
def grille_pixels(largeur, hauteur):
    """Points de l'image (8 x 6) servant à comparer et moyenner des homographies."""
    xs = np.linspace(0.05, 0.95, 8) * largeur
    ys = np.linspace(0.05, 0.95, 6) * hauteur
    return np.array([(x, y) for y in ys for x in xs], dtype=np.float32)


def projeter(H, pixels):
    """Pixels -> mètres, avec NaN pour les pixels au-dessus de l'horizon (tribunes, ciel)."""
    homog = np.c_[pixels, np.ones(len(pixels))] @ H.T
    sortie = homog[:, :2] / homog[:, 2:3]
    sortie[homog[:, 2] <= 0] = np.nan
    return sortie


def normaliser(H):
    """H est définie à un facteur près : on fixe H[2,2] = 1 (évite que les nombres explosent)."""
    return H / H[2, 2]


def deplacer(H, M, de, vers):
    """H valable pour l'image « de » -> H valable pour l'image « vers », avec le mouvement de la caméra.
    M[i] : pixels de l'image i -> pixels de l'image i+1 (même formule qu'en Phase 5)."""
    for i in range(de, vers):
        H = H @ np.linalg.inv(M[i])
    for i in range(de - 1, vers - 1, -1):
        H = H @ M[i]
    return H


def ecart_m(Ha, Hb, grille, t):
    """Distance médiane (mètres) entre ce que disent deux homographies, sur la partie terrain de l'image."""
    a, b = projeter(Ha, grille), projeter(Hb, grille)
    dedans = (
        (a[:, 0] > -10)
        & (a[:, 0] < t["longueur"] + 10)
        & (a[:, 1] > -10)
        & (a[:, 1] < t["largeur"] + 10)
        & ~np.isnan(b).any(axis=1)
    )
    if dedans.sum() < 4:
        return np.inf
    return float(np.median(np.linalg.norm(a[dedans] - b[dedans], axis=1)))


def moyenne_homographies(liste, grille, t):
    """Moyenne robuste de plusieurs H : on projette la grille avec chacune, on prend la médiane
    point par point, puis on recalcule UNE homographie qui passe au mieux par ces médianes.
    """
    if len(liste) == 1:
        return liste[0]
    proj = np.array([projeter(H, grille) for H in liste])  # (n_H, n_points, 2)
    dedans = ~np.isnan(proj).any(axis=(0, 2))
    dedans &= (np.abs(proj) < 3 * max(t["longueur"], t["largeur"])).all(axis=(0, 2))
    if dedans.sum() < 6:
        return liste[len(liste) // 2]
    H, _ = cv2.findHomography(grille[dedans], np.median(proj[:, dedans], axis=0), 0)
    return liste[len(liste) // 2] if H is None else H / H[2, 2]


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "match_clip.mp4"
    chemin_modele = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else RACINE / "models" / "terrain_keypoints.pt"
    )
    tracker = sys.argv[3] if len(sys.argv) > 3 else "bytetrack.yaml"
    stem = Path(nom).stem
    video = RACINE / "data" / "videos" / nom
    chemin_config = RACINE / "configs" / f"{stem}.yaml"
    chemin_csv = (
        RACINE / "data" / "outputs" / f"{stem}_{Path(tracker).stem}_stitched.csv"
    )
    sorties = RACINE / "data" / "outputs"
    dossier = sorties / f"{stem}_calibration_auto"

    if not video.exists():
        sys.exit(f"Erreur : vidéo introuvable : {video}")
    if not chemin_modele.exists():
        sys.exit(
            f"Erreur : modèle introuvable : {chemin_modele}\n"
            "Télécharge terrain_keypoints.pt depuis Colab (cellule 8) et mets-le dans models/."
        )
    t = lire_config(chemin_config, "terrain_complet")
    if t.get("modele") != "terrain_complet":
        sys.exit(
            f"Erreur : {chemin_config} décrit un terrain « {t.get('modele')} ».\n"
            "La calibration automatique a besoin du terrain ENTIER : remplace la section terrain par\n"
            + CONFIGS_PAR_DEFAUT["terrain_complet"]
        )
    config = yaml.safe_load(chemin_config.read_text(encoding="utf-8"))
    reglages = {**PAR_DEFAUT, **(config.get("calibration_auto") or {})}
    positions = np.array(list(reperes_terrain(t).values()), dtype=np.float32)
    if t.get("dimensions_estimees", False):
        print(
            "Attention : longueur et largeur du terrain = valeurs ESTIMÉES (105 x 68 m). Les marquages\n"
            "(surfaces, rond central) sont réglementaires, mais les distances entre eux en dépendent.\n"
            "Si tu connais les vraies dimensions du stade, mets-les dans la config.\n"
        )

    from ultralytics import YOLO  # importé ici : le reste du fichier marche sans

    modele = YOLO(str(chemin_modele))
    n_points_modele = (
        modele.model.model[-1].kpt_shape[0]
        if hasattr(modele.model.model[-1], "kpt_shape")
        else None
    )
    if n_points_modele is not None and n_points_modele != len(positions):
        sys.exit(
            f"Erreur : le modèle renvoie {n_points_modele} points, le terrain en décrit {len(positions)}."
        )

    boites = {}
    if chemin_csv.exists():
        df = pd.read_csv(chemin_csv)
        for n, g in df.groupby("image"):
            boites[int(n)] = g[["x1", "y1", "x2", "y2"]].to_numpy()
    else:
        print(
            "(Pas de CSV de pistes : les joueurs ne seront pas masqués pour le flux optique.)"
        )

    # 1. UN seul passage sur la vidéo (un match de 45 min ne tient pas en mémoire) :
    #    mouvement de la caméra entre images + points clés toutes les « pas_images » images
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    taille = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    S = np.diag([ECHELLE, ECHELLE, 1.0])
    S_inv = np.linalg.inv(S)
    M, H_det, lignes_csv = [], {}, []
    gris_avant = masque_avant = None

    def meme_plan(a, b):
        """Vrai si les images a et b sont dans le MÊME plan large (le flux optique peut les relier)."""
        return bool(est_large[a] and est_large[b] and numero_plan[a] == numero_plan[b])

    # Phase 8.4 : plans du match TV (split_shots.py). Sans ce fichier : un seul plan = toute la vidéo.
    plans = lire_plans(stem)
    numero_plan, est_large = plan_par_image(plans, total + 1000)
    if plans is not None:
        print(
            f"Plans : on calibre seulement les {int((plans['type'] == 'large').sum())} plans larges "
            f"sur {len(plans)}. Jamais de flux optique à travers une coupure."
        )
    n = 0
    print(
        f"{total} images ({total / fps / 60:.1f} min). Modèle sur 1 image sur {reglages['pas_images']}..."
    )
    while True:
        ok, image = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(
            cv2.resize(image, None, fx=ECHELLE, fy=ECHELLE), cv2.COLOR_BGR2GRAY
        )
        masque = masque_points(image, boites.get(n, [])) if est_large[n] else None
        if gris_avant is not None:
            if meme_plan(n - 1, n):
                m_demi, _ = mouvement(gris_avant, gris, masque_avant)
                M.append(np.eye(3) if m_demi is None else S_inv @ m_demi @ S)
            else:
                M.append(None)  # coupure ou plan ignoré : aucun lien entre les 2 images
        gris_avant, masque_avant = gris, masque

        infos = {
            "points_detectes": 0,
            "points_gardes": 0,
            "erreur_m": np.nan,
            "refus": "pas analysée" if est_large[n] else "plan ignoré",
        }
        if est_large[n] and n % reglages["pas_images"] == 0:
            res = detecter_points(modele, image)
            if res is None:
                infos["refus"] = "terrain non détecté"
            else:
                H, infos = homographie_depuis_points(*res, positions, reglages)
                if H is not None:
                    H_det[n] = H
        lignes_csv.append({"image": n, "temps_s": round(n / fps, 3), **infos})
        n += 1
        if n % 500 == 0:
            print(f"  {n}/{total} images, {len(H_det)} calibrées par les points clés")
    cap.release()
    n_images = n
    if not H_det:
        sys.exit(
            "Erreur : aucune image n'a pu être calibrée par les points clés. Regarde la colonne « refus »\n"
            "du CSV, ou calibre à la main (calibrate.py + propagate_homography.py)."
        )
    M.append(None)  # pour avoir n_images éléments
    grille = grille_pixels(*taille)

    # 2. Calibrations « qui sautent » : on compare chacune à ses voisines (jusqu'à 4 de chaque côté,
    #    à moins de 1 s), ramenées sur la même image par le flux optique. Si elle n'est pas d'accord
    #    avec la MAJORITÉ d'entre elles (médiane), c'est elle qui est fausse.
    #    (Médiane et pas minimum : 2 images fausses de suite seraient sinon « d'accord entre elles ».)
    ancres = sorted(H_det)
    max_ecart_images = int(reglages["propagation_max_s"] * fps)
    rayon = int(fps)
    for idx, k in enumerate(ancres):
        voisines = [
            j
            for j in ancres[max(0, idx - 4) : idx] + ancres[idx + 1 : idx + 5]
            if abs(j - k) <= rayon and numero_plan[j] == numero_plan[k]
        ]
        if len(voisines) < 2:
            continue  # pas assez d'avis pour juger
        avis = [
            ecart_m(H_det[k], deplacer(H_det[j], M, j, k), grille, t) for j in voisines
        ]
        if np.median(avis) > reglages["saut_max_m"]:
            lignes_csv[k]["refus"] = "saut (incohérente avec ses voisines)"
    for ligne in lignes_csv:
        if ligne["refus"].startswith("saut"):
            del H_det[ligne["image"]]
    ancres = sorted(H_det)
    if not ancres:
        sys.exit("Erreur : toutes les calibrations ont été rejetées (sauts).")

    # 3. Homographie finale de chaque image
    #    a) Images loin de toute calibration : flux optique depuis la plus proche.
    #       Deux passages (vers l'avant puis vers l'arrière) : chaque image ne coûte qu'UNE multiplication,
    #       même pour un match entier.
    H_avant, d_avant = [None] * n_images, np.full(n_images, np.inf)
    for i in range(n_images):
        if i in H_det:
            H_avant[i], d_avant[i] = H_det[i], 0
        elif i > 0 and H_avant[i - 1] is not None and M[i - 1] is not None:
            H_avant[i], d_avant[i] = (
                normaliser(H_avant[i - 1] @ np.linalg.inv(M[i - 1])),
                d_avant[i - 1] + 1,
            )
    H_arriere, d_arriere = [None] * n_images, np.full(n_images, np.inf)
    for i in range(n_images - 1, -1, -1):
        if i in H_det:
            H_arriere[i], d_arriere[i] = H_det[i], 0
        elif i < n_images - 1 and H_arriere[i + 1] is not None and M[i] is not None:
            H_arriere[i], d_arriere[i] = (
                normaliser(H_arriere[i + 1] @ M[i]),
                d_arriere[i + 1] + 1,
            )
    #    b) Images proches de calibrations : moyenne de toutes celles à ±lissage_s (anti-tremblement)
    fenetre = int(round(reglages["lissage_s"] * fps))
    H = np.zeros((n_images, 3, 3))
    for i in range(n_images):
        g, d = np.searchsorted(ancres, i - fenetre), np.searchsorted(
            ancres, i + fenetre, side="right"
        )
        voisines = (
            [k for k in ancres[g:d] if numero_plan[k] == numero_plan[i]]
            if est_large[i]
            else []
        )
        if not est_large[i]:
            H[i], source, distance = np.nan, "plan ignoré", None
        elif voisines:
            H[i] = moyenne_homographies(
                [deplacer(H_det[k], M, k, i) for k in voisines], grille, t
            )
            source, distance = "points", min(abs(k - i) for k in voisines)
        elif H_avant[i] is None and H_arriere[i] is None:
            H[i], source, distance = (
                np.nan,
                "aucune",
                None,
            )  # plan large sans AUCUNE calibration
        else:
            source = "flux"
            if d_avant[i] <= d_arriere[i]:
                H[i], distance = H_avant[i], int(d_avant[i])
            else:
                H[i], distance = H_arriere[i], int(d_arriere[i])
        H[i] /= H[i][2, 2]
        lignes_csv[i].update(
            {
                "source": source,
                "ancres_moyennees": len(voisines),
                "distance_ancre_s": (
                    np.nan if distance is None else round(distance / fps, 2)
                ),
                "fiable": distance is not None and distance <= max_ecart_images,
            }
        )
    sorties.mkdir(parents=True, exist_ok=True)
    np.save(sorties / f"{stem}_homographies.npy", H)
    qualite = pd.DataFrame(lignes_csv)
    qualite.to_csv(sorties / f"{stem}_calibration_auto.csv", index=False)

    # 4. Contrôle visuel : lignes du terrain redessinées
    dossier.mkdir(parents=True, exist_ok=True)
    avec_video = n_images / fps <= VIDEO_CONTROLE_MAX_S
    writer = (
        cv2.VideoWriter(
            str(sorties / f"{stem}_lignes.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            taille,
        )
        if avec_video
        else None
    )
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(n_images):
            ok, image = cap.read()
            if not ok:
                break
            if not avec_video and i % CONTROLE_TOUS_LES:
                continue
            calibree = np.isfinite(H[i]).all()
            if not calibree and not avec_video:
                continue  # plan ignoré : pas d'image de contrôle
            controle = dessiner_lignes_sur_image(image, H[i], t) if calibree else image
            q = lignes_csv[i]
            texte = f"image {i}  {q['source']}" + (
                "" if q["fiable"] else "  PEU FIABLE"
            )
            cv2.putText(
                controle,
                texte,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3,
            )
            if writer is not None:
                writer.write(controle)
            if i % CONTROLE_TOUS_LES == 0:
                cv2.imwrite(str(dossier / f"lignes_{i:05d}.jpg"), controle)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    # 5. Résumé
    analysees = qualite[~qualite["refus"].isin(["pas analysée", "plan ignoré"])]
    print(f"\nImages analysées par le modèle : {len(analysees)}")
    print(
        f"  calibrées par les points clés : {len(ancres)} ({100 * len(ancres) / len(analysees):.0f} %)"
    )
    print(f"  refusées : {(analysees['refus'] != '').sum()}, dont :")
    for raison, nb in (
        analysees.loc[analysees["refus"] != "", "refus"].value_counts().items()
    ):
        print(f"    {raison:40s} {nb}")
    erreurs = analysees.loc[analysees["refus"] == "", "erreur_m"]
    if len(erreurs):
        print(
            f"Erreur de validation croisée (point caché) : médiane {erreurs.median():.2f} m, "
            f"90 % des images sous {erreurs.quantile(0.9):.2f} m"
        )
    a_calibrer = qualite[qualite["source"] != "plan ignoré"]
    if len(a_calibrer) < len(qualite):
        print(
            f"Images de plans ignorés (gros plans, ralentis...) : {len(qualite) - len(a_calibrer)} (pas de H)"
        )
    print(
        f"Images des plans larges : {len(a_calibrer)}, dont "
        f"{(a_calibrer['source'] == 'points').mean() * 100:.0f} % par les points clés, "
        f"{(a_calibrer['source'] == 'flux').mean() * 100:.0f} % comblées par le flux optique, "
        f"{(a_calibrer['source'] == 'aucune').mean() * 100:.0f} % sans calibration possible, "
        f"{(~a_calibrer['fiable']).sum()} peu fiables (> {reglages['propagation_max_s']} s d'une calibration, ou aucune)"
    )
    print(f"\nHomographies : {sorties / f'{stem}_homographies.npy'}")
    print(f"Qualité      : {sorties / f'{stem}_calibration_auto.csv'}")
    print(
        f"Contrôles    : {dossier}"
        + (f"  et vidéo {sorties / f'{stem}_lignes.mp4'}" if avec_video else "")
    )


if __name__ == "__main__":
    main()
