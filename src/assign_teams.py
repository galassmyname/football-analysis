"""Phase 4 : regrouper les joueurs par couleur de maillot (K-means).

Principe :
1. Pour chaque ID (pistes recollées), on prend jusqu'à 10 images réparties sur sa piste.
2. Sur chaque image, on découpe le torse et on retire les pixels d'herbe.
3. On place chaque ID sur une « roue des couleurs » (un vote sur toute la piste) :
   - la DIRECTION du point = la teinte moyenne des pixels VIFS du torse (jaune, bleu, rouge...) ;
   - la DISTANCE au centre = la proportion de pixels vifs.
   Un chasuble (coloré) est loin du centre ; une veste blanche, noire ou grise reste au centre.
   (Version 1 en Lab abandonnée le 20/12 : le bleu pâle y était confondu avec le blanc.)
4. K-means regroupe les points de la roue en K groupes.
5. Le K-means ne connaît pas les noms des équipes : il produit une mosaïque par groupe,
   et c'est TOI qui dis quel groupe est « jaunes », « bleus » ou « autres ».

Entrée  : data/outputs/<video>_<tracker>_stitched.csv  (produit par stitch_tracks.py)
Sorties : data/outputs/<video>_<tracker>_teams.csv     (colonne groupe ajoutée, -1 = non classé)
          data/outputs/<video>_<tracker>_teams/groupe_<k>.jpg  (mosaïque de chaque groupe)
          data/outputs/<video>_<tracker>_teams.mp4     (vidéo colorée par groupe)

Utilisation :
    python src/assign_teams.py test_clip_1080p.mp4 bytetrack.yaml 3
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

RACINE = Path(__file__).resolve().parent.parent
CLASSE_PERSONNE = 0
CLASSE_BALLON = 32
MIN_IMAGES = 12  # pistes plus courtes (< 0,5 s) : pas assez fiables, non classées
NB_ECHANTILLONS = 10  # images utilisées par ID pour le vote de couleur
GRAINE = 42  # même résultat à chaque lancement
# Herbe = teinte verte assez saturée (teinte de 0 à 180 dans OpenCV).
# On commence à 40 et pas à 35 pour ne pas effacer les chasubles jaune fluo (teinte ~30).
HERBE_TEINTE_MIN, HERBE_TEINTE_MAX, HERBE_SAT_MIN = 40, 85, 60
# Pixel « vif » : assez saturé (pas blanc/gris) et assez lumineux (pas noir).
SAT_VIVE, VAL_VIVE = 50, 70
# Couleurs d'affichage des groupes dans la vidéo (BGR)
PALETTE = [
    (0, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (255, 0, 255),
    (0, 255, 0),
    (255, 255, 255),
]


def pixels_torse(image, boite):
    """Pixels du torse (20 % à 60 % de la hauteur, 20 % à 80 % de la largeur), herbe retirée."""
    x1, y1, x2, y2 = (int(v) for v in boite)
    h, l = y2 - y1, x2 - x1
    torse = image[
        max(0, y1 + int(0.2 * h)) : y1 + int(0.6 * h),
        max(0, x1 + int(0.2 * l)) : x1 + int(0.8 * l),
    ]
    if torse.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    hsv = cv2.cvtColor(torse, cv2.COLOR_BGR2HSV)
    herbe = (
        (hsv[..., 0] >= HERBE_TEINTE_MIN)
        & (hsv[..., 0] <= HERBE_TEINTE_MAX)
        & (hsv[..., 1] >= HERBE_SAT_MIN)
    )
    return hsv[~herbe]  # tableau (nb_pixels, 3) : H, S, V


def couleur_par_id(df, cap):
    """Renvoie {id: point (x, y) sur la roue des couleurs} et {id: (image, boite)}."""
    pers = df[df["classe"] == CLASSE_PERSONNE]
    tailles = pers.groupby("id").size()
    ids = tailles[tailles >= MIN_IMAGES].index

    # Quelles images lire, et pour quels IDs ? (on lit chaque image une seule fois)
    a_lire = {}  # numéro d'image -> liste de (id, boite)
    for i in ids:
        lignes = pers[pers["id"] == i].sort_values("image")
        choix = np.linspace(
            0, len(lignes) - 1, min(NB_ECHANTILLONS, len(lignes))
        ).astype(int)
        for _, l in lignes.iloc[choix].iterrows():
            a_lire.setdefault(int(l["image"]), []).append(
                (int(i), (l["x1"], l["y1"], l["x2"], l["y2"]))
            )

    pixels = {int(i): [] for i in ids}
    exemple = {}
    for numero in sorted(a_lire):
        cap.set(cv2.CAP_PROP_POS_FRAMES, numero)
        ok, image = cap.read()
        if not ok:
            continue
        for i, boite in a_lire[numero]:
            pixels[i].append(pixels_torse(image, boite))
            # On garde l'exemple où le joueur est le plus grand (le plus lisible)
            hauteur = boite[3] - boite[1]
            if i not in exemple or hauteur > exemple[i][2]:
                exemple[i] = (image.copy(), boite, hauteur)

    couleurs = {}
    for i, morceaux in pixels.items():
        tous = np.concatenate(morceaux) if morceaux else np.empty((0, 3))
        if len(tous) < 20:  # pas assez de pixels non-herbe pour décider
            continue
        vifs = (tous[:, 1] >= SAT_VIVE) & (tous[:, 2] >= VAL_VIVE)
        proportion = vifs.mean()  # 0 = aucun pixel coloré, 1 = tout coloré
        if vifs.any():
            # La teinte est un ANGLE (0 à 180 dans OpenCV = 0° à 360°) : 179 et 1 sont voisins.
            # On fait donc la moyenne des vecteurs (cos, sin), pas la moyenne des nombres.
            angle = tous[vifs, 0].astype(float) * 2 * np.pi / 180
            direction = np.array([np.cos(angle).mean(), np.sin(angle).mean()])
        else:
            direction = np.zeros(2)
        couleurs[i] = proportion * direction
    return couleurs, {i: (e[0], e[1]) for i, e in exemple.items()}


def mosaique(exemples, ids, titre):
    """Assemble les torses des IDs d'un groupe en une seule image."""
    vignettes = []
    for i in ids:
        image, (x1, y1, x2, y2) = exemples[i]
        crop = image[max(0, int(y1)) : int(y2), max(0, int(x1)) : int(x2)]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (80, 160))
        crop = cv2.copyMakeBorder(
            crop, 25, 5, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        cv2.putText(crop, str(i), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        vignettes.append(crop)
    if not vignettes:
        return None
    par_ligne = 10
    while len(vignettes) % par_ligne:  # compléter la dernière ligne avec du blanc
        vignettes.append(np.full_like(vignettes[0], 255))
    lignes = [
        np.hstack(vignettes[k : k + par_ligne])
        for k in range(0, len(vignettes), par_ligne)
    ]
    grille = np.vstack(lignes)
    bandeau = np.full((40, grille.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(bandeau, titre, (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([bandeau, grille])


def dessiner_video(video, sortie, df, couleur_groupe):
    """Vidéo de contrôle : chaque joueur encadré de la couleur moyenne de son groupe."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    taille = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    writer = cv2.VideoWriter(str(sortie), cv2.VideoWriter_fourcc(*"mp4v"), fps, taille)
    if not writer.isOpened():
        cap.release()
        sys.exit(f"Erreur : impossible de créer la vidéo : {sortie}")
    par_image = dict(tuple(df.groupby("image")))
    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            for _, l in par_image.get(n, pd.DataFrame()).iterrows():
                x1, y1, x2, y2 = int(l["x1"]), int(l["y1"]), int(l["x2"]), int(l["y2"])
                if l["classe"] == CLASSE_BALLON:
                    cv2.circle(
                        image, ((x1 + x2) // 2, (y1 + y2) // 2), 8, (255, 255, 255), 2
                    )
                    continue
                g = int(l["groupe"])
                coul = couleur_groupe.get(g, (128, 128, 128))  # gris = non classé
                cv2.rectangle(image, (x1, y1), (x2, y2), coul, 3)
                texte = f"{int(l['id'])} G{g}" if g >= 0 else f"{int(l['id'])} ?"
                cv2.putText(
                    image, texte, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, coul, 2
                )
            writer.write(image)
            n += 1
    finally:
        cap.release()
        writer.release()


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    video = RACINE / "data" / "videos" / nom
    stem = f"{Path(nom).stem}_{Path(tracker).stem}"
    entree = RACINE / "data" / "outputs" / f"{stem}_stitched.csv"
    sortie_csv = RACINE / "data" / "outputs" / f"{stem}_teams.csv"
    dossier = RACINE / "data" / "outputs" / f"{stem}_teams"
    sortie_video = RACINE / "data" / "outputs" / f"{stem}_teams.mp4"

    if not entree.exists():
        sys.exit(f"Erreur : {entree} introuvable. Lance d'abord stitch_tracks.py.")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")

    df = pd.read_csv(entree)
    try:
        couleurs, exemples = couleur_par_id(df, cap)
    finally:
        cap.release()
    if len(couleurs) < k:
        sys.exit(
            f"Erreur : seulement {len(couleurs)} IDs classables, moins que K = {k}."
        )

    # K-means sur les points de la roue des couleurs (une ligne = un joueur)
    ids = sorted(couleurs)
    X = np.array([couleurs[i] for i in ids])
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=GRAINE).fit(X)
    groupe_de = dict(zip(ids, kmeans.labels_.tolist()))

    couleur_groupe = {g: PALETTE[g % len(PALETTE)] for g in range(k)}

    # CSV : -1 pour les IDs non classés (pistes trop courtes, ballon)
    df["groupe"] = df["id"].map(lambda i: groupe_de.get(int(i), -1))
    df.loc[df["classe"] != CLASSE_PERSONNE, "groupe"] = -1
    df.to_csv(sortie_csv, index=False)

    # Mosaïques + bilan
    dossier.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(ids)} IDs classés en {k} groupes (inertie K-means : {kmeans.inertia_:.2f})\n"
    )
    for g in range(k):
        membres = [i for i in ids if groupe_de[i] == g]
        x, y = kmeans.cluster_centers_[g]
        teinte = np.degrees(np.arctan2(y, x)) % 360  # 0° rouge, 60° jaune, 200° bleu
        vivacite = np.hypot(x, y)  # 0 = neutre, 1 = très coloré
        print(
            f"Groupe {g} : {len(membres):2d} IDs  | teinte {teinte:3.0f}°  vivacité {vivacite:.2f}"
            f"  | IDs : {membres}"
        )
        img = mosaique(exemples, membres, f"Groupe {g} ({len(membres)} IDs)")
        if img is not None:
            cv2.imwrite(str(dossier / f"groupe_{g}.jpg"), img)
    non_classes = sorted(set(df.loc[df["classe"] == CLASSE_PERSONNE, "id"]) - set(ids))
    print(f"\nNon classés (pistes trop courtes) : {len(non_classes)} IDs")
    print(f"CSV : {sortie_csv}")
    print(f"Mosaïques : {dossier}")

    print("Écriture de la vidéo de contrôle...")
    dessiner_video(video, sortie_video, df, couleur_groupe)
    print(f"Vidéo : {sortie_video}")


if __name__ == "__main__":
    main()
