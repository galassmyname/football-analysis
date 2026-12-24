"""Phase 5.2 : calibration d'une image et homographie image -> terrain (en mètres).

Principe :
1. Le fichier configs/<video>.yaml décrit le terrain (dimensions, éventuellement estimées).
   Rien n'est écrit en dur dans le code : un autre terrain = un autre fichier de config.
2. Une fenêtre s'ouvre sur une image du clip. Pour chaque repère proposé
   (coins, milieu de terrain, rond central, surface...), tu cliques dessus,
   ou tu appuies sur [s] s'il n'est pas visible.
3. Avec au moins 4 repères, on calcule l'HOMOGRAPHIE H : la matrice 3x3 qui transforme
   un pixel (x, y) de l'image en une position (X, Y) en mètres sur le terrain.
4. Contrôles : l'erreur de chaque repère en mètres, les lignes du terrain redessinées
   sur l'image, et la vue de dessus.

Deux modèles de terrain :
- « surface_11 » : les marquages RÉGLEMENTAIRES d'un terrain à 11 (surfaces, point de penalty).
  Ils sont identiques sur tous les terrains à 11 : aucune dimension à deviner.
- « dimensions » : un terrain décrit par sa longueur et sa largeur (valeurs à fournir ou estimer).

Utilisation :
    python src/calibrate.py video2_1080p.mp4 449 surface_11   # image n° 449, modèle surface_11
    python src/calibrate.py test_clip_1080p.mp4 0 dimensions
Touches dans la fenêtre : clic = placer le repère, [s] passer, [z] annuler, [q] terminer.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

RACINE = Path(__file__).resolve().parent.parent
FENETRE = "Calibration"
PX_PAR_METRE = 10        # échelle de la vue de dessus
MARGE_M = 5              # marge autour du terrain dans la vue de dessus (mètres)

CONFIGS_PAR_DEFAUT = {
    "surface_11": """\
# Marquages réglementaires d'un terrain à 11 (Lois du jeu IFAB), en mètres.
# Repère : origine au MILIEU de la ligne de but visible ;
#          X = vers le centre du terrain ; Y = le long de la ligne de but (gauche < 0 < droite sur l'image).
terrain:
  modele: surface_11
  grande_surface_profondeur: 16.5
  grande_surface_largeur: 40.32
  petite_surface_profondeur: 5.5
  petite_surface_largeur: 18.32
  point_penalty: 11.0
  rayon_arc: 9.15
  dimensions_estimees: false
""",
    "terrain_complet": """\
# Terrain ENTIER (Phase 8 : calibration automatique par points clés). Longueurs en mètres.
# Repère : X le long de la longueur (0 = ligne de but de GAUCHE sur l'image),
#          Y le long de la largeur (0 = ligne de touche du FOND, celle loin de la caméra).
# Les marquages (surfaces, rond central, penalty) sont RÉGLEMENTAIRES (IFAB) : identiques partout.
# Longueur et largeur VARIENT selon le stade (100-110 x 64-75 m en international) :
# 105 x 68 = valeur courante, ESTIMÉE tant que tu ne connais pas les vraies mesures du stade.
terrain:
  modele: terrain_complet
  longueur: 105.0
  largeur: 68.0
  grande_surface_profondeur: 16.5
  grande_surface_largeur: 40.32
  petite_surface_profondeur: 5.5
  petite_surface_largeur: 18.32
  point_penalty: 11.0
  rayon_arc: 9.15
  dimensions_estimees: true
""",
    "dimensions": """\
# Description du terrain de cette vidéo (toutes les longueurs en mètres).
# Repère : X le long de la longueur (0 = ligne de but de GAUCHE sur l'image),
#          Y le long de la largeur (0 = ligne de touche du FOND).
# ATTENTION : valeurs ESTIMÉES. Remplace-les si tu connais les vraies mesures.
terrain:
  modele: dimensions
  longueur: 60.0
  largeur: 40.0
  rayon_rond_central: 6.0
  surface_profondeur: 12.0      # distance ligne de but -> ligne avant de la surface
  surface_largeur: 24.0
  dimensions_estimees: true
""",
}


def lire_config(chemin, modele="dimensions"):
    """Lit la config du terrain ; la crée à partir du modèle choisi si elle n'existe pas."""
    if not chemin.exists():
        if modele not in CONFIGS_PAR_DEFAUT:
            sys.exit(f"Erreur : modèle inconnu « {modele} » (choix : {', '.join(CONFIGS_PAR_DEFAUT)}).")
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(CONFIGS_PAR_DEFAUT[modele], encoding="utf-8")
        print(f"Config créée (modèle {modele}) : {chemin}")
    return yaml.safe_load(chemin.read_text(encoding="utf-8"))["terrain"]


def reperes_surface_11(t):
    """Repères réglementaires autour d'un but (origine au milieu de la ligne de but)."""
    gp, gl = t["grande_surface_profondeur"], t["grande_surface_largeur"] / 2
    pp, pl = t["petite_surface_profondeur"], t["petite_surface_largeur"] / 2
    arc = np.sqrt(t["rayon_arc"] ** 2 - (gp - t["point_penalty"]) ** 2)   # 7,31 m
    return {
        "grande surface : coin sur ligne de but, gauche": (0, -gl),
        "grande surface : coin sur ligne de but, droite": (0, gl),
        "grande surface : coin avant gauche": (gp, -gl),
        "grande surface : coin avant droit": (gp, gl),
        "petite surface : coin sur ligne de but, gauche": (0, -pl),
        "petite surface : coin sur ligne de but, droite": (0, pl),
        "petite surface : coin avant gauche": (pp, -pl),
        "petite surface : coin avant droit": (pp, pl),
        "point de penalty": (t["point_penalty"], 0),
        # L'arc de surface coupe la ligne avant de la grande surface en 2 points (Pythagore)
        "arc : croisement avec la surface, gauche": (gp, -arc),
        "arc : croisement avec la surface, droite": (gp, arc),
    }


def lignes_surface_11(t):
    """Lignes réglementaires autour d'un but."""
    gp, gl = t["grande_surface_profondeur"], t["grande_surface_largeur"] / 2
    pp, pl = t["petite_surface_profondeur"], t["petite_surface_largeur"] / 2
    p, r = t["point_penalty"], t["rayon_arc"]
    # Arc de surface : la partie du cercle (centre = point de penalty) située hors de la surface
    demi_angle = np.arccos((gp - p) / r)
    angles = np.linspace(-demi_angle, demi_angle, 30)
    return [
        np.array([(0, -gl - 10), (0, gl + 10)], dtype=float),                       # ligne de but
        np.array([(0, -gl), (gp, -gl), (gp, gl), (0, gl)], dtype=float),           # grande surface
        np.array([(0, -pl), (pp, -pl), (pp, pl), (0, pl)], dtype=float),           # petite surface
        np.stack([p + r * np.cos(angles), r * np.sin(angles)], axis=1),             # arc de surface
        np.array([(p - 0.2, 0), (p + 0.2, 0)], dtype=float),                        # point de penalty
    ]


def reperes_terrain_complet(t):
    """Les 32 points clés du terrain entier, DANS L'ORDRE où le modèle de points clés les renvoie.

    Ordre déduit du jeu de données Roboflow « football-field-detection » (indices 0 à 31) et vérifié
    à l'œil sur 3 images annotées par le modèle. Mais positions RÉGLEMENTAIRES (IFAB), pas celles
    du code Roboflow (qui utilise une surface de 20,15 x 41 m).
    Hypothèse à confirmer par les erreurs de reprojection : les points 10, 11, 18, 19 sont les
    croisements de l'arc de cercle avec la ligne avant de la grande surface (à ± 7,31 m du centre).
    """
    L, W = t["longueur"], t["largeur"]
    c = W / 2
    gp, gl = t["grande_surface_profondeur"], t["grande_surface_largeur"] / 2
    pp, pl = t["petite_surface_profondeur"], t["petite_surface_largeur"] / 2
    p, r = t["point_penalty"], t["rayon_arc"]
    arc = np.sqrt(r ** 2 - (gp - p) ** 2)            # 7,31 m
    points = [
        ("coin fond gauche", 0, 0),
        ("ligne de but gauche x grande surface, fond", 0, c - gl),
        ("ligne de but gauche x petite surface, fond", 0, c - pl),
        ("ligne de but gauche x petite surface, proche", 0, c + pl),
        ("ligne de but gauche x grande surface, proche", 0, c + gl),
        ("coin proche gauche", 0, W),
        ("petite surface gauche : coin avant fond", pp, c - pl),
        ("petite surface gauche : coin avant proche", pp, c + pl),
        ("point de penalty gauche", p, c),
        ("grande surface gauche : coin avant fond", gp, c - gl),
        ("arc gauche x surface, fond", gp, c - arc),
        ("arc gauche x surface, proche", gp, c + arc),
        ("grande surface gauche : coin avant proche", gp, c + gl),
        ("ligne médiane x touche fond", L / 2, 0),
        ("ligne médiane x rond central, fond", L / 2, c - r),
        ("ligne médiane x rond central, proche", L / 2, c + r),
        ("ligne médiane x touche proche", L / 2, W),
        ("grande surface droite : coin avant fond", L - gp, c - gl),
        ("arc droit x surface, fond", L - gp, c - arc),
        ("arc droit x surface, proche", L - gp, c + arc),
        ("grande surface droite : coin avant proche", L - gp, c + gl),
        ("point de penalty droit", L - p, c),
        ("petite surface droite : coin avant fond", L - pp, c - pl),
        ("petite surface droite : coin avant proche", L - pp, c + pl),
        ("coin fond droit", L, 0),
        ("ligne de but droite x grande surface, fond", L, c - gl),
        ("ligne de but droite x petite surface, fond", L, c - pl),
        ("ligne de but droite x petite surface, proche", L, c + pl),
        ("ligne de but droite x grande surface, proche", L, c + gl),
        ("coin proche droit", L, W),
        ("rond central : côté gauche", L / 2 - r, c),
        ("rond central : côté droit", L / 2 + r, c),
    ]
    return {nom: (x, y) for nom, x, y in points}


def lignes_terrain_complet(t):
    """Toutes les lignes d'un terrain entier (mètres)."""
    L, W = t["longueur"], t["largeur"]
    c = W / 2
    gp, gl = t["grande_surface_profondeur"], t["grande_surface_largeur"] / 2
    pp, pl = t["petite_surface_profondeur"], t["petite_surface_largeur"] / 2
    p, r = t["point_penalty"], t["rayon_arc"]
    tour = np.linspace(0, 2 * np.pi, 65)
    demi = np.arccos((gp - p) / r)
    a = np.linspace(-demi, demi, 30)
    return [
        np.array([(0, 0), (L, 0), (L, W), (0, W), (0, 0)], dtype=float),             # contour
        np.array([(L / 2, 0), (L / 2, W)], dtype=float),                             # ligne médiane
        np.stack([L / 2 + r * np.cos(tour), c + r * np.sin(tour)], axis=1),           # rond central
        np.array([(0, c - gl), (gp, c - gl), (gp, c + gl), (0, c + gl)], dtype=float),         # surfaces
        np.array([(L, c - gl), (L - gp, c - gl), (L - gp, c + gl), (L, c + gl)], dtype=float),
        np.array([(0, c - pl), (pp, c - pl), (pp, c + pl), (0, c + pl)], dtype=float),
        np.array([(L, c - pl), (L - pp, c - pl), (L - pp, c + pl), (L, c + pl)], dtype=float),
        np.stack([p + r * np.cos(a), c + r * np.sin(a)], axis=1),                      # arcs
        np.stack([L - p - r * np.cos(a), c + r * np.sin(a)], axis=1),
        np.array([(p - 0.2, c), (p + 0.2, c)], dtype=float),                           # points de penalty
        np.array([(L - p - 0.2, c), (L - p + 0.2, c)], dtype=float),
    ]


def reperes_terrain(t):
    """Position en mètres de chaque repère possible, selon le modèle de terrain."""
    if t.get("modele") == "surface_11":
        return reperes_surface_11(t)
    if t.get("modele") == "terrain_complet":
        return reperes_terrain_complet(t)
    L, W, R = t["longueur"], t["largeur"], t["rayon_rond_central"]
    p, l = t["surface_profondeur"], t["surface_largeur"]
    haut, bas = (W - l) / 2, (W + l) / 2          # côtés de la surface (fond / proche)
    return {
        "coin fond gauche": (0, 0), "coin fond droit": (L, 0),
        "coin proche gauche": (0, W), "coin proche droit": (L, W),
        "milieu ligne de touche fond": (L / 2, 0), "milieu ligne de touche proche": (L / 2, W),
        "rond central cote fond": (L / 2, W / 2 - R), "rond central cote proche": (L / 2, W / 2 + R),
        "point central": (L / 2, W / 2),
        "surface gauche coin avant fond": (p, haut), "surface gauche coin avant proche": (p, bas),
        "surface droite coin avant fond": (L - p, haut), "surface droite coin avant proche": (L - p, bas),
    }


def lignes_terrain(t):
    """Les lignes du terrain, chacune comme une suite de points en mètres."""
    if t.get("modele") == "surface_11":
        return lignes_surface_11(t)
    if t.get("modele") == "terrain_complet":
        return lignes_terrain_complet(t)
    L, W, R = t["longueur"], t["largeur"], t["rayon_rond_central"]
    p, l = t["surface_profondeur"], t["surface_largeur"]
    haut, bas = (W - l) / 2, (W + l) / 2
    angles = np.linspace(0, 2 * np.pi, 65)
    return [
        np.array([(0, 0), (L, 0), (L, W), (0, W), (0, 0)], dtype=float),     # contour
        np.array([(L / 2, 0), (L / 2, W)], dtype=float),                     # ligne médiane
        np.stack([L / 2 + R * np.cos(angles), W / 2 + R * np.sin(angles)], axis=1),  # rond central
        np.array([(0, haut), (p, haut), (p, bas), (0, bas)], dtype=float),   # surface gauche
        np.array([(L, haut), (L - p, haut), (L - p, bas), (L, bas)], dtype=float),  # surface droite
    ]


def calculer_homographie(points_image, points_terrain):
    """H transforme les pixels en mètres. Renvoie H et l'erreur de chaque repère (en mètres)."""
    src = np.array(points_image, dtype=np.float32)
    dst = np.array(points_terrain, dtype=np.float32)
    H, _ = cv2.findHomography(src, dst, 0)        # 0 = moindres carrés sur tous les points
    if H is None:
        raise ValueError("Homographie impossible : repères alignés ou mal placés.")
    projetes = image_vers_terrain(H, src)
    erreurs = np.linalg.norm(projetes - dst, axis=1)
    return H, erreurs


def image_vers_terrain(H, points):
    """Applique H à des pixels (N x 2) et renvoie les positions en mètres (N x 2)."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def dessiner_lignes_sur_image(image, H, t):
    """Contrôle n°1 : on reprojette les lignes théoriques du terrain sur l'image."""
    H_inv = np.linalg.inv(H)                       # mètres -> pixels
    sortie = image.copy()
    h_img, w_img = image.shape[:2]
    for ligne in lignes_terrain(t):
        # On découpe chaque ligne en petits morceaux de 0,5 m. Pourquoi : sur une image TV, une partie
        # du terrain est HORS de l'image, parfois « derrière » la caméra (au-delà de l'horizon).
        # Ces morceaux-là donneraient des traits absurdes : on ne dessine que ceux qui sont devant.
        morceaux = [ligne[:1]]
        for a, b in zip(ligne[:-1], ligne[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
            morceaux.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
        m = np.concatenate(morceaux)
        homog = np.c_[m, np.ones(len(m))] @ H_inv.T
        devant = homog[:, 2] > 1e-9
        pix = homog[:, :2] / np.where(devant, homog[:, 2], 1)[:, None]
        devant &= (np.abs(pix) < 4 * max(h_img, w_img)).all(axis=1)
        for debut, fin in zip(*_segments(devant)):
            cv2.polylines(sortie, [pix[debut:fin].astype(np.int32)], False, (255, 0, 255), 3)
    return sortie


def _segments(masque):
    """Débuts et fins des suites de True dans un tableau de booléens."""
    d = np.diff(np.r_[0, masque.astype(int), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def vue_de_dessus(image, H, t):
    """Contrôle n°2 : l'image « vue d'avion », avec les lignes théoriques par-dessus."""
    tous = np.concatenate(lignes_terrain(t))
    x_min, y_min = tous.min(axis=0) - MARGE_M          # zone affichée = lignes + marge
    x_max, y_max = tous.max(axis=0) + MARGE_M
    # Matrice qui passe des mètres aux pixels de la vue de dessus (échelle + décalage)
    S = np.array([[PX_PAR_METRE, 0, -x_min * PX_PAR_METRE],
                  [0, PX_PAR_METRE, -y_min * PX_PAR_METRE],
                  [0, 0, 1]], dtype=float)
    taille = (int((x_max - x_min) * PX_PAR_METRE), int((y_max - y_min) * PX_PAR_METRE))
    dessus = cv2.warpPerspective(image, S @ H, taille)
    for ligne in lignes_terrain(t):
        pts = image_vers_terrain(S, ligne).astype(np.int32)
        cv2.polylines(dessus, [pts], False, (255, 0, 255), 2)
    return dessus


def cliquer_points(image, noms):
    """Fenêtre interactive : renvoie {nom du repère: (x, y) en pixels de l'image d'origine}."""
    echelle = min(1.0, 1600 / image.shape[1])     # la fenêtre doit tenir sur l'écran
    clic = {"pt": None}

    def souris(evenement, x, y, flags, param):
        if evenement == cv2.EVENT_LBUTTONDOWN:
            clic["pt"] = (x / echelle, y / echelle)

    cv2.namedWindow(FENETRE)
    cv2.setMouseCallback(FENETRE, souris)
    points, k = {}, 0
    while k < len(noms):
        affichage = image.copy()
        for nom, (x, y) in points.items():
            cv2.circle(affichage, (int(x), int(y)), 8, (0, 0, 255), -1)
            cv2.putText(affichage, nom, (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.rectangle(affichage, (0, 0), (affichage.shape[1], 60), (0, 0, 0), -1)
        cv2.putText(affichage, f"Clique : {noms[k]}   [s] passer  [z] annuler  [q] terminer"
                               f"   ({len(points)} points)",
                    (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow(FENETRE, cv2.resize(affichage, None, fx=echelle, fy=echelle))
        touche = cv2.waitKey(30) & 0xFF
        if clic["pt"] is not None:
            points[noms[k]] = clic["pt"]
            clic["pt"] = None
            k += 1
        elif touche == ord("s"):
            k += 1
        elif touche == ord("z") and points:
            dernier = list(points)[-1]
            del points[dernier]
            k = noms.index(dernier)                # on revient à ce repère
        elif touche == ord("q"):
            break
    cv2.destroyAllWindows()
    return points


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    numero = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    modele = sys.argv[3] if len(sys.argv) > 3 else "dimensions"   # utilisé si la config n'existe pas
    stem = Path(nom).stem
    video = RACINE / "data" / "videos" / nom
    chemin_config = RACINE / "configs" / f"{stem}.yaml"
    chemin_calib = RACINE / "configs" / f"{stem}_calibration_{numero:03d}.json"
    dossier = RACINE / "data" / "outputs" / f"{stem}_calibration"

    t = lire_config(chemin_config, modele)
    if t.get("dimensions_estimees"):
        print("ATTENTION : dimensions du terrain ESTIMÉES -> toutes les distances seront des estimations.")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, numero)
    ok, image = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Erreur : impossible de lire l'image {numero}.")

    reperes = reperes_terrain(t)
    points = cliquer_points(image, list(reperes))
    if len(points) < 4:
        sys.exit(f"Erreur : {len(points)} repère(s) cliqué(s), il en faut au moins 4.")

    noms = list(points)
    H, erreurs = calculer_homographie([points[n] for n in noms], [reperes[n] for n in noms])

    print(f"\nHomographie calculée avec {len(noms)} repères. Erreur de chaque repère :")
    for n, e in zip(noms, erreurs):
        print(f"  {n:34s} {e:5.2f} m")
    print(f"Erreur moyenne : {erreurs.mean():.2f} m")
    if len(noms) == 4:
        print("(Avec exactement 4 repères, l'erreur vaut toujours 0 : ce n'est PAS une preuve."
              " Clique 5 repères ou plus pour pouvoir vérifier.)")

    chemin_calib.parent.mkdir(parents=True, exist_ok=True)
    chemin_calib.write_text(json.dumps({
        "video": nom, "image": numero, "H_image_vers_terrain": H.tolist(),
        "points": {n: list(points[n]) for n in noms},
        "erreur_moyenne_m": float(erreurs.mean()),
        "dimensions_estimees": bool(t.get("dimensions_estimees")),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    dossier.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dossier / f"lignes_{numero:03d}.jpg"), dessiner_lignes_sur_image(image, H, t))
    cv2.imwrite(str(dossier / f"vue_dessus_{numero:03d}.jpg"), vue_de_dessus(image, H, t))
    print(f"\nCalibration : {chemin_calib}")
    print(f"Contrôles   : {dossier}  (lignes_*.jpg et vue_dessus_*.jpg)")


if __name__ == "__main__":
    main()
