"""Phase 5.4 : chaque joueur en MÈTRES sur une vue de dessus du terrain.

Principe :
1. Pour chaque boîte, on prend le point des PIEDS (milieu du bas) : c'est le seul point
   qui touche le sol, et l'homographie n'est valable que pour le plan du sol.
2. On le convertit en mètres avec l'homographie de SON image (calculée en 5.3,
   car le drone bouge : chaque image a sa propre homographie).
3. On repère les objets IMMOBILES (plots, drapeaux) que YOLO a pris pour des personnes :
   en mètres, ils ne bougent pas, alors qu'un joueur bouge toujours un peu.
   (En pixels, on ne pouvait pas le voir : le drone fait « bouger » tout l'écran.)
4. On dessine une vue de dessus : lignes du terrain + un point par joueur, couleur de son équipe.

Entrées : data/outputs/<video>_<tracker>_pitch.csv     (filter_pitch.py)
          data/outputs/<video>_homographies.npy         (propagate_homography.py)
          configs/<video>.yaml                          (calibrate.py)
Sorties : data/outputs/<video>_<tracker>_positions.csv  (image, temps_s, id, groupe, x_m, y_m, immobile)
          data/outputs/<video>_<tracker>_vue2d.mp4      (vidéo d'origine | vue de dessus, côte à côte)
          data/outputs/<video>_<tracker>_vue2d/immobiles.jpg  (mosaïque des IDs retirés, à vérifier)

Utilisation :
    python src/pitch_view.py video2_clip.mp4
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from assign_teams import PALETTE, mosaique
from calibrate import image_vers_terrain, lignes_terrain

RACINE = Path(__file__).resolve().parent.parent
CLASSE_PERSONNE = 0
CLASSE_BALLON = 32
PX_PAR_METRE = 12  # échelle de la vue de dessus
MARGE_M = 3  # marge autour de la zone affichée (mètres)
ZONE_MAX_M = 120  # sécurité : on n'affiche jamais plus grand qu'un terrain à 11
# Objet immobile : 90 % de ses positions à moins de RAYON_IMMOBILE du point médian,
# sur au moins DUREE_MIN_S secondes (sinon on n'a pas assez de recul pour juger)
RAYON_IMMOBILE_M = 1.0
DUREE_MIN_S = 1.0
# Immobile ne veut pas dire objet : un entraîneur ou un enfant qui attend ne bouge pas non plus.
# Un plot est PETIT : sa boîte est bien plus basse que celle des personnes au même niveau de
# l'image (même distance de la caméra). OBJET = immobile ET taille relative < TAILLE_OBJET_MAX.
TAILLE_OBJET_MAX = 0.5  # plot ~0,3 m / enfant ~1,3 m -> ~0,25 ; enfant / adulte -> ~0,7
VOISINAGE_Y = 0.08  # « même niveau » : pieds à moins de 8 % de la hauteur de l'image


def pieds_en_metres(df, H):
    """Ajoute x_m, y_m : point des pieds de chaque boîte, converti avec l'homographie de son image."""
    df = df.copy()
    px = ((df["x1"] + df["x2"]) / 2).to_numpy()
    py = df["y2"].to_numpy()
    x_m = np.full(len(df), np.nan)
    y_m = np.full(len(df), np.nan)
    images = df["image"].to_numpy()
    for n in np.unique(images):
        if n >= len(H):
            continue
        sel = images == n
        pts = np.stack([px[sel], py[sel]], axis=1)
        terrain = image_vers_terrain(H[n], pts)
        x_m[sel], y_m[sel] = terrain[:, 0], terrain[:, 1]
    df["x_m"], df["y_m"] = x_m, y_m
    return df


def trouver_immobiles(pers, fps):
    """IDs qui ne bougent pas sur le terrain. Renvoie {id: rayon à 90 % en mètres}."""
    immobiles = {}
    for i, g in pers.groupby("id"):
        if len(g) < DUREE_MIN_S * fps:
            continue
        centre = g[["x_m", "y_m"]].median().to_numpy()
        dist = np.linalg.norm(g[["x_m", "y_m"]].to_numpy() - centre, axis=1)
        rayon = float(np.percentile(dist, 90))
        if rayon < RAYON_IMMOBILE_M:
            immobiles[int(i)] = rayon
    return immobiles


def taille_relative(pers, hauteur_image):
    """Pour chaque ID : hauteur de sa boîte / hauteur médiane des AUTRES personnes au même niveau.

    Même niveau dans l'image = même distance de la caméra, donc même échelle :
    on peut comparer les tailles. Renvoie {id: rapport médian} (NaN si jamais de voisin).
    """
    rapports = {}
    for _, g in pers.groupby("image"):
        ids = g["id"].to_numpy()
        pieds = g["y2"].to_numpy()
        h = (g["y2"] - g["y1"]).to_numpy()
        for k in range(len(g)):
            voisins = (np.abs(pieds - pieds[k]) < VOISINAGE_Y * hauteur_image) & (
                ids != ids[k]
            )
            if voisins.any():
                rapports.setdefault(int(ids[k]), []).append(
                    h[k] / np.median(h[voisins])
                )
    return {i: float(np.median(r)) for i, r in rapports.items()}


def zone_affichee(t, positions):
    """Zone de la vue de dessus (mètres) : lignes du terrain + là où sont les joueurs."""
    tous = np.concatenate(lignes_terrain(t))
    if len(positions):
        bas, haut = np.nanpercentile(positions, [1, 99], axis=0)
        tous = np.vstack([tous, bas, haut])
    mini = tous.min(axis=0) - MARGE_M
    maxi = tous.max(axis=0) + MARGE_M
    centre = (mini + maxi) / 2
    demi = np.minimum((maxi - mini) / 2, ZONE_MAX_M / 2)
    return centre - demi, centre + demi


def fond_terrain(t, mini, maxi):
    """Image du terrain vu de dessus : herbe + lignes. Le but est en haut.

    Repère : x_m = distance depuis la ligne de but (vers le bas de l'image),
             y_m = position le long de la ligne de but (vers la droite).
    Renvoie l'image et la matrice S qui passe des mètres aux pixels.
    """
    S = np.array(
        [
            [0, PX_PAR_METRE, -mini[1] * PX_PAR_METRE],  # u = y_m
            [PX_PAR_METRE, 0, -mini[0] * PX_PAR_METRE],  # v = x_m
            [0, 0, 1],
        ],
        dtype=float,
    )
    largeur = int((maxi[1] - mini[1]) * PX_PAR_METRE)
    hauteur = int((maxi[0] - mini[0]) * PX_PAR_METRE)
    fond = np.full((hauteur, largeur, 3), (40, 110, 40), dtype=np.uint8)
    for k in range(0, hauteur, 5 * PX_PAR_METRE):  # bandes tous les 5 m
        if (k // (5 * PX_PAR_METRE)) % 2:
            fond[k : k + 5 * PX_PAR_METRE] = (45, 125, 45)
    for ligne in lignes_terrain(t):
        pts = image_vers_terrain(S, ligne).astype(np.int32)
        cv2.polylines(fond, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
    return fond, S


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    stem_video = Path(nom).stem
    stem = f"{stem_video}_{Path(tracker).stem}"
    video = RACINE / "data" / "videos" / nom
    sorties = RACINE / "data" / "outputs"
    entree = sorties / f"{stem}_pitch.csv"
    chemin_h = sorties / f"{stem_video}_homographies.npy"
    chemin_config = RACINE / "configs" / f"{stem_video}.yaml"
    sortie_csv = sorties / f"{stem}_positions.csv"
    sortie_video = sorties / f"{stem}_vue2d.mp4"
    dossier = sorties / f"{stem}_vue2d"

    for chemin, script in [
        (entree, "filter_pitch.py"),
        (chemin_h, "propagate_homography.py"),
        (chemin_config, "calibrate.py"),
    ]:
        if not chemin.exists():
            sys.exit(f"Erreur : {chemin} introuvable. Lance d'abord {script}.")
    H = np.load(chemin_h)
    t = yaml.safe_load(chemin_config.read_text(encoding="utf-8"))["terrain"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)

    # 1-2. Pieds -> mètres. On garde les personnes sur le terrain et classées (groupe >= 0), + le ballon
    df = pd.read_csv(entree)
    garde = (
        (df["classe"] == CLASSE_PERSONNE) & df["sur_terrain"] & (df["groupe"] >= 0)
    ) | (df["classe"] == CLASSE_BALLON)
    df = pieds_en_metres(df[garde], H)
    df["temps_s"] = df["image"] / fps

    # 3. Immobiles, puis parmi eux les OBJETS (immobiles et petits)
    pers = df[df["classe"] == CLASSE_PERSONNE]
    immobiles = trouver_immobiles(pers, fps)
    tailles = taille_relative(pers, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    objets = {i for i in immobiles if tailles.get(i, np.nan) < TAILLE_OBJET_MAX}
    est_personne = df["classe"] == CLASSE_PERSONNE
    df["immobile"] = df["id"].isin(immobiles) & est_personne
    df["objet"] = df["id"].isin(objets) & est_personne
    colonnes = [
        "image",
        "temps_s",
        "id",
        "classe",
        "groupe",
        "x_m",
        "y_m",
        "immobile",
        "objet",
    ]
    df[colonnes].to_csv(sortie_csv, index=False, float_format="%.2f")

    joueurs = df[est_personne & ~df["objet"]]
    print(f"Personnes sur le terrain : {joueurs['id'].nunique()} IDs")
    print(
        f"Immobiles (rayon à 90 % < {RAYON_IMMOBILE_M} m sur >= {DUREE_MIN_S} s) : {len(immobiles)}"
    )
    for i, r in sorted(immobiles.items()):
        t_rel = tailles.get(i, np.nan)
        verdict = "OBJET retiré" if i in objets else "personne arrêtée, gardée"
        print(
            f"  ID {i:4d} : bouge de {r:.2f} m, taille relative {t_rel:.2f} -> {verdict}"
        )
    print(
        "\nPosition médiane par ID (x = distance à la ligne de but, y = le long de la ligne) :"
    )
    for i, g in joueurs.groupby("id"):
        print(
            f"  ID {int(i):4d}  groupe {int(g['groupe'].iloc[0])}  "
            f"x = {g['x_m'].median():6.1f} m   y = {g['y_m'].median():6.1f} m   ({len(g)} images)"
        )

    # 4. Vidéo côte à côte : image d'origine | vue de dessus
    mini, maxi = zone_affichee(t, joueurs[["x_m", "y_m"]].to_numpy())
    fond, S = fond_terrain(t, mini, maxi)
    hauteur_video = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    largeur_video = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_sortie = 540  # on réduit pour un fichier léger
    l_gauche = int(largeur_video * h_sortie / hauteur_video)
    echelle_fond = h_sortie / fond.shape[0]
    l_droite = int(fond.shape[1] * echelle_fond)
    writer = cv2.VideoWriter(
        str(sortie_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (l_gauche + l_droite, h_sortie),
    )
    par_image = dict(tuple(df.groupby("image")))
    exemples = {}
    dossier.mkdir(parents=True, exist_ok=True)
    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            vue = fond.copy()
            lignes = par_image.get(n)
            if lignes is not None:
                for _, l in lignes.iterrows():
                    i = int(l["id"])
                    if l["classe"] == CLASSE_BALLON:
                        couleur = (255, 255, 255)
                    elif l["objet"]:
                        couleur = (128, 128, 128)
                    else:
                        couleur = PALETTE[int(l["groupe"]) % len(PALETTE)]
                    # Sur l'image d'origine : boîte + ID
                    cv2.rectangle(
                        image,
                        (int(l["x1"]), int(l["y1"])),
                        (int(l["x2"]), int(l["y2"])),
                        couleur,
                        2,
                    )
                    cv2.putText(
                        image,
                        str(i),
                        (int(l["x1"]), int(l["y1"]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        couleur,
                        2,
                    )
                    # Sur la vue de dessus : un point à la position en mètres
                    if np.isfinite(l["x_m"]):
                        u, v = image_vers_terrain(S, np.array([[l["x_m"], l["y_m"]]]))[
                            0
                        ].astype(int)
                        if 0 <= u < vue.shape[1] and 0 <= v < vue.shape[0]:
                            rayon = 5 if l["classe"] == CLASSE_BALLON else 9
                            cv2.circle(vue, (u, v), rayon, couleur, -1, cv2.LINE_AA)
                            cv2.circle(vue, (u, v), rayon, (0, 0, 0), 1, cv2.LINE_AA)
                            if l["classe"] == CLASSE_PERSONNE:
                                cv2.putText(
                                    vue,
                                    str(i),
                                    (u + 10, v + 5),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    1,
                                    cv2.LINE_AA,
                                )
                    hauteur = l["y2"] - l["y1"]
                    if i in immobiles and (
                        i not in exemples or hauteur > exemples[i][2]
                    ):
                        exemples[i] = (
                            image.copy(),
                            (l["x1"], l["y1"], l["x2"], l["y2"]),
                            hauteur,
                        )
            cv2.putText(
                vue,
                f"{n / fps:5.1f} s",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )
            gauche = cv2.resize(image, (l_gauche, h_sortie))
            droite = cv2.resize(vue, (l_droite, h_sortie))
            writer.write(np.hstack([gauche, droite]))
            n += 1
    finally:
        cap.release()
        writer.release()

    if immobiles:
        ordre = sorted(exemples, key=lambda i: (i not in objets, i))  # objets d'abord
        titre = (
            f"Immobiles : objets retires {sorted(objets)} / personnes arretees gardees"
        )
        img = mosaique({i: e[:2] for i, e in exemples.items()}, ordre, titre)
        if img is not None:
            cv2.imwrite(str(dossier / "immobiles.jpg"), img)
    cv2.imwrite(str(dossier / "terrain_vide.jpg"), fond)
    print(f"\nCSV    : {sortie_csv}")
    print(f"Vidéo  : {sortie_video}")
    print(f"Contrôle : {dossier}  (immobiles.jpg)")


if __name__ == "__main__":
    main()
