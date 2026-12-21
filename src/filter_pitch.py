"""Phase 5.1 : garder uniquement les personnes qui sont SUR le terrain.

Principe :
1. Sur chaque image, on fabrique un MASQUE du terrain : les pixels d'herbe (vert),
   puis on bouche les trous (lignes blanches, joueurs) et on garde la plus grande zone.
2. Pour chaque boîte, on regarde le point des PIEDS (milieu du bas de la boîte) :
   c'est lui qui touche le sol, pas le centre de la boîte.
3. Un ID est « sur le terrain » si ses pieds sont dans le masque sur au moins
   la moitié des images où il apparaît (un vote, comme pour les équipes).

Entrée  : data/outputs/<video>_<tracker>_teams.csv   (produit par assign_teams.py)
Sorties : data/outputs/<video>_<tracker>_pitch.csv   (colonnes pieds_sur_terrain et sur_terrain)
          data/outputs/<video>_<tracker>_pitch/masque_<n>.jpg  (contrôle du masque sur 4 images)
          data/outputs/<video>_<tracker>_pitch/exclus.jpg      (mosaïque des IDs retirés)

Utilisation :
    python src/filter_pitch.py test_clip_1080p.mp4 bytetrack.yaml
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from assign_teams import mosaique

RACINE = Path(__file__).resolve().parent.parent
CLASSE_PERSONNE = 0
ECHELLE = 0.5            # le masque est calculé en demi-résolution : 4 fois moins de pixels
# Herbe : la teinte exacte CHANGE d'une vidéo à l'autre (pelouse extérieure vive ~ 45-60,
# gazon synthétique intérieur jaune-vert ~ 30-34). On ne fixe donc pas la teinte :
# on la MESURE sur chaque image (pic de l'histogramme des teintes vertes, moitié basse).
# Teintes OpenCV : 0 à 180 (rouge 0, jaune 30, vert 60, bleu 120).
TEINTES_POSSIBLES = (20, 95)   # où l'on cherche le pic : du jaune-vert au vert-bleu
VOISINAGE = 15                 # pixels candidats : pic ± 15 de teinte
PERCENTILES = (2, 98)          # largeur de la plage = 96 % des teintes du voisinage (mesurée)
MARGE_TEINTE = 2               # petite tolérance de chaque côté
SAT_MIN, VAL_MIN = 40, 30      # assez coloré et pas noir
TEINTE_PAR_DEFAUT = 60         # si aucun vert n'est trouvé (caméra vers les tribunes)
NOYAU_OUVERTURE = 15     # en pixels (demi-résolution) : supprime les fines zones vertes parasites
NOYAU_FERMETURE = 31     # en pixels (demi-résolution) : bouche les lignes et les joueurs
MARGE_BORD = 10          # tolérance (demi-résolution) pour les pieds posés sur la ligne de touche
SEUIL_VOTE = 0.5         # un ID est gardé si ses pieds sont sur le terrain >= 50 % du temps


def teinte_herbe(hsv):
    """Plage de teintes de l'herbe (min, max), mesurée sur la moitié basse de l'image.

    La moitié basse d'une image de match est presque toujours du terrain : c'est là
    que l'on mesure. On ne compte que les pixels assez colorés (pas les lignes blanches).
    1) pic de l'histogramme des teintes = couleur de l'herbe ;
    2) largeur = percentiles 2-98 des teintes proches du pic. Un gazon synthétique
       uniforme donne une plage étroite (et exclut un mur beige tout proche en teinte),
       une vraie pelouse irrégulière une plage plus large.
    """
    bas = hsv[hsv.shape[0] // 2:]
    t, s, v = bas[..., 0], bas[..., 1], bas[..., 2]
    ok = (s >= SAT_MIN) & (v >= VAL_MIN) & (t >= TEINTES_POSSIBLES[0]) & (t <= TEINTES_POSSIBLES[1])
    if ok.sum() < 0.05 * ok.size:          # moins de 5 % de vert : pas de terrain visible en bas
        return TEINTE_PAR_DEFAUT - 25, TEINTE_PAR_DEFAUT + 25
    teintes = t[ok].ravel()
    histo = np.bincount(teintes, minlength=181)
    histo = np.convolve(histo, np.ones(5) / 5, mode="same")   # lissage : évite un pic isolé
    pic = int(np.argmax(histo))
    proches = teintes[np.abs(teintes.astype(int) - pic) <= VOISINAGE]
    bas_t, haut_t = np.percentile(proches, PERCENTILES)
    return int(bas_t) - MARGE_TEINTE, int(haut_t) + MARGE_TEINTE


def masque_terrain(image):
    """Renvoie un masque binaire (0/255) du terrain, en demi-résolution."""
    petite = cv2.resize(image, None, fx=ECHELLE, fy=ECHELLE)
    hsv = cv2.cvtColor(petite, cv2.COLOR_BGR2HSV)
    t_min, t_max = teinte_herbe(hsv)
    vert_min = np.array([max(t_min, 0), SAT_MIN, VAL_MIN])
    vert_max = np.array([min(t_max, 180), 255, 255])
    vert = cv2.inRange(hsv, vert_min, vert_max)

    # Ouverture = érosion puis dilatation : coupe les liaisons fines (grillage vert, arbres)
    # qui relieraient le terrain à des zones vertes extérieures
    petit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (NOYAU_OUVERTURE, NOYAU_OUVERTURE))
    vert = cv2.morphologyEx(vert, cv2.MORPH_OPEN, petit)

    # Fermeture = dilatation puis érosion : remplit les « trous » (lignes, joueurs)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (NOYAU_FERMETURE, NOYAU_FERMETURE))
    ferme = cv2.morphologyEx(vert, cv2.MORPH_CLOSE, noyau)

    # On ne garde que la plus grande zone verte : c'est le terrain
    nb, etiquettes, stats, _ = cv2.connectedComponentsWithStats(ferme)
    if nb <= 1:
        return np.zeros_like(ferme)
    plus_grande = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])   # l'étiquette 0 est le fond
    masque = np.where(etiquettes == plus_grande, 255, 0).astype(np.uint8)

    # On remplit les trous intérieurs restants (gros groupe de joueurs) en dessinant le contour plein
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(masque, contours, -1, 255, thickness=cv2.FILLED)

    # Petite marge pour les joueurs dont les pieds sont pile sur la ligne de touche
    return cv2.dilate(masque, np.ones((MARGE_BORD, MARGE_BORD), np.uint8))


def image_controle(image, masque, lignes):
    """Terrain teinté en vert, pieds en vert (dedans) ou rouge (dehors)."""
    grand = cv2.resize(masque, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    teinte = image.copy()
    teinte[grand > 0] = (0.6 * teinte[grand > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    for _, l in lignes.iterrows():
        pieds = (int((l["x1"] + l["x2"]) / 2), int(l["y2"]))
        couleur = (0, 255, 0) if l["pieds_sur_terrain"] else (0, 0, 255)
        cv2.circle(teinte, pieds, 8, couleur, -1)
        cv2.putText(teinte, str(int(l["id"])), (pieds[0] + 10, pieds[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)
    return teinte


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    video = RACINE / "data" / "videos" / nom
    stem = f"{Path(nom).stem}_{Path(tracker).stem}"
    entree = RACINE / "data" / "outputs" / f"{stem}_teams.csv"
    sortie_csv = RACINE / "data" / "outputs" / f"{stem}_pitch.csv"
    dossier = RACINE / "data" / "outputs" / f"{stem}_pitch"

    if not entree.exists():
        sys.exit(f"Erreur : {entree} introuvable. Lance d'abord assign_teams.py.")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    df = pd.read_csv(entree)
    df["pieds_sur_terrain"] = False
    par_image = dict(tuple(df.groupby("image")))
    controles = set(np.linspace(0, total - 1, 4).astype(int).tolist())   # 4 images de contrôle
    exemples = {}                 # id -> (image, boite) la plus grande, pour la mosaïque
    dossier.mkdir(parents=True, exist_ok=True)

    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            lignes = par_image.get(n)
            if lignes is not None:
                masque = masque_terrain(image)
                h, w = masque.shape
                for idx, l in lignes.iterrows():
                    # Point des pieds, ramené en demi-résolution
                    px = int((l["x1"] + l["x2"]) / 2 * ECHELLE)
                    py = int(l["y2"] * ECHELLE)
                    dedans = 0 <= px < w and 0 <= py < h and masque[py, px] > 0
                    df.at[idx, "pieds_sur_terrain"] = bool(dedans)
                    i = int(l["id"])
                    hauteur = l["y2"] - l["y1"]
                    if l["classe"] == CLASSE_PERSONNE and (i not in exemples or hauteur > exemples[i][2]):
                        exemples[i] = (image.copy(), (l["x1"], l["y1"], l["x2"], l["y2"]), hauteur)
                if n in controles:
                    cv2.imwrite(str(dossier / f"masque_{n:03d}.jpg"),
                                image_controle(image, masque, df.loc[lignes.index]))
            n += 1
            if n % 96 == 0:
                print(f"{n}/{total} images traitées")
    finally:
        cap.release()

    # Vote par ID : proportion d'images où les pieds sont sur le terrain
    pers = df[df["classe"] == CLASSE_PERSONNE]
    proportion = pers.groupby("id")["pieds_sur_terrain"].mean()
    gardes = set(proportion[proportion >= SEUIL_VOTE].index)
    df["sur_terrain"] = df["id"].isin(gardes) | (df["classe"] != CLASSE_PERSONNE)
    df.to_csv(sortie_csv, index=False)

    # Bilan : on ne regarde que les IDs classés en Phase 4 (groupe >= 0)
    classes = pers[pers["groupe"] >= 0].groupby("id")["groupe"].first()
    exclus = sorted(i for i in classes.index if i not in gardes)
    print(f"\nIDs classés en Phase 4 : {len(classes)}")
    print(f"  gardés (sur le terrain) : {len(classes) - len(exclus)}")
    print(f"  exclus (hors terrain)   : {len(exclus)} -> {exclus}")
    print("\nPar groupe (gardés / total) :")
    for g in sorted(classes.unique()):
        membres = classes[classes == g].index
        print(f"  groupe {g} : {sum(i in gardes for i in membres)}/{len(membres)}")

    img = mosaique({i: exemples[i][:2] for i in exemples}, [i for i in exclus if i in exemples],
                   f"Exclus ({len(exclus)} IDs)")
    if img is not None:
        cv2.imwrite(str(dossier / "exclus.jpg"), img)
    print(f"\nCSV : {sortie_csv}")
    print(f"Contrôles : {dossier}  (masque_*.jpg et exclus.jpg)")


if __name__ == "__main__":
    main()
