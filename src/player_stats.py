"""Phase 6.2 : distance parcourue, vitesses et sprints de chaque joueur.

Principe :
  vitesse = distance entre 2 images / temps entre 2 images (1/fps seconde).
  On part des positions LISSÉES (6.1), sinon le tremblement fausserait tout.

Ce qu'on calcule par piste (= par ID ; un enfant peut avoir plusieurs pistes) :
  - distance parcourue (m), durée de présence (s)
  - vitesse moyenne et vitesse max (km/h)
  - distance par ZONE d'intensité (marche, trot, course, sprint), comme les GPS des clubs pros
  - nombre de sprints : passages au-dessus de SEUIL_SPRINT pendant au moins SPRINT_MIN_S

Contrôle de vraisemblance :
  Un pic de vitesse irréaliste qui dure une fraction de seconde n'est pas un joueur :
  c'est une ERREUR de mesure (boîte coupée par un autre joueur -> les « pieds » sautent,
  et loin de la caméra 1 pixel vaut beaucoup de mètres ; ou ID qui saute d'un joueur à un autre).
  - Vitesse max plausible : réglable PAR VIDÉO dans configs/<video>.yaml
        joueurs:
          vitesse_max_kmh: 25     # enfants ~25, adultes amateurs ~32, pros ~36
  - Les instants au-dessus (± MARGE_S) sont « aberrants » : retirés de la distance,
    des zones et de la vitesse max. Le reste de la piste est GARDÉ.
  - Si plus de PART_ABERRANTE_MAX de la piste est aberrante, toute la piste est « suspecte ».

Entrée  : data/outputs/<video>_<tracker>_smooth.csv   (smooth_positions.py)
Sorties : data/outputs/<video>_<tracker>_stats_joueurs.csv
          data/outputs/<video>_<tracker>_stats.jpg     (graphiques)

Utilisation :
    python src/player_stats.py video2_clip.mp4
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parent.parent
KMH = 3.6  # 1 m/s = 3,6 km/h
# Zones d'intensité (km/h) : seuils courants pour des adultes. Des enfants atteindront
# rarement « sprint » : on peut baisser ces seuils, mais il faut alors le dire.
ZONES = [("marche", 0, 7), ("trot", 7, 14), ("course", 14, 20), ("sprint", 20, 99)]
SEUIL_SPRINT = 20  # km/h
SPRINT_MIN_S = 1.0  # un sprint dure au moins 1 s
VITESSE_MAX_DEFAUT = 36  # km/h, si la config ne dit rien (meilleurs pros)
MARGE_S = 0.25  # on retire aussi 0,25 s autour d'un pic (le lissage l'a étalé)
PART_ABERRANTE_MAX = (
    0.10  # au-delà de 10 % de la piste aberrante : piste entière suspecte
)
COULEURS = {"jaunes": "gold", "rouges": "tab:red"}


def vitesses(g, fps):
    """Vitesse (km/h) à chaque image d'une piste, à partir des positions lissées."""
    dx = np.diff(g["x_m"].to_numpy())
    dy = np.diff(g["y_m"].to_numpy())
    di = np.diff(g["image"].to_numpy())  # 1 en général (les trous ont été comblés)
    pas = np.hypot(dx, dy)
    v = pas / (di / fps) * KMH
    return pas, v


def nb_sprints(v, fps):
    """Nombre de passages au-dessus de SEUIL_SPRINT qui durent au moins SPRINT_MIN_S."""
    au_dessus = np.concatenate([[False], v >= SEUIL_SPRINT, [False]])
    debuts = np.flatnonzero(~au_dessus[:-1] & au_dessus[1:])
    fins = np.flatnonzero(au_dessus[:-1] & ~au_dessus[1:])
    return int(np.sum((fins - debuts) >= SPRINT_MIN_S * fps))


def instants_aberrants(v, vmax, fps):
    """Masque des pas aberrants : vitesse > vmax, élargi de MARGE_S de chaque côté."""
    mauvais = v > vmax
    marge = int(MARGE_S * fps)
    if marge and mauvais.any():
        noyau = np.ones(2 * marge + 1)
        mauvais = np.convolve(mauvais.astype(float), noyau, mode="same") > 0
    return mauvais


def lire_vitesse_max(chemin_config):
    if chemin_config.exists():
        config = yaml.safe_load(chemin_config.read_text(encoding="utf-8")) or {}
        v = (config.get("joueurs") or {}).get("vitesse_max_kmh")
        if v:
            return float(v)
    print(
        f"(Pas de « joueurs: vitesse_max_kmh » dans {chemin_config.name} : {VITESSE_MAX_DEFAUT} km/h par défaut)"
    )
    return float(VITESSE_MAX_DEFAUT)


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    stem = f"{Path(nom).stem}_{Path(tracker).stem}"
    sorties = RACINE / "data" / "outputs"
    entree = sorties / f"{stem}_smooth.csv"
    sortie_csv = sorties / f"{stem}_stats_joueurs.csv"
    sortie_img = sorties / f"{stem}_stats.jpg"
    if not entree.exists():
        sys.exit(f"Erreur : {entree} introuvable. Lance d'abord smooth_positions.py.")
    vmax = lire_vitesse_max(RACINE / "configs" / f"{Path(nom).stem}.yaml")

    df = pd.read_csv(entree)
    fin = df.loc[df["image"].idxmax()]
    fps = fin["image"] / fin["temps_s"]
    joueurs = df[df["id"] >= 0]  # -1 = ballon

    lignes, courbes = [], {}
    for i, g in joueurs.groupby("id"):
        g = g.sort_values("image")
        pas, v = vitesses(g, fps)
        aberrant = instants_aberrants(v, vmax, fps)
        bons_pas, bonnes_v = pas[~aberrant], v[~aberrant]
        # Pendant un pic retiré, le joueur a quand même avancé : on compte la ligne droite
        # entre sa dernière position fiable et la suivante (au lieu de 0 m).
        bouche = 0.0
        xs, ys = g["x_m"].to_numpy(), g["y_m"].to_numpy()
        bord = np.diff(np.concatenate([[0], aberrant.astype(int), [0]]))
        for d, f in zip(np.flatnonzero(bord == 1), np.flatnonzero(bord == -1)):
            if d > 0 and f < len(pas):  # un point fiable avant ET après
                bouche += float(np.hypot(xs[f] - xs[d], ys[f] - ys[d]))
        duree = len(g) / fps
        duree_valide = max(len(bons_pas) / fps, 1 / fps)
        ligne = {
            "id": int(i),
            "equipe": g["equipe"].iloc[0],
            "duree_s": round(duree, 1),
            "distance_m": round(bons_pas.sum() + bouche, 1),
            "vitesse_moy_kmh": round(bons_pas.sum() / duree_valide * KMH, 1),
            "vitesse_max_kmh": round(
                float(bonnes_v.max()) if len(bonnes_v) else 0.0, 1
            ),
            "sprints": nb_sprints(np.where(aberrant, 0, v), fps),
            "aberrant_s": round(aberrant.sum() / fps, 2),
            "pic_retire_kmh": (
                round(float(v[aberrant].max()), 1) if aberrant.any() else 0.0
            ),
        }
        for zone, bas, haut in ZONES:
            ligne[f"m_{zone}"] = round(
                bons_pas[(bonnes_v >= bas) & (bonnes_v < haut)].sum(), 1
            )
        ligne["suspecte"] = (
            bool(aberrant.mean() > PART_ABERRANTE_MAX) if len(v) else False
        )
        lignes.append(ligne)
        courbes[int(i)] = (
            g["temps_s"].to_numpy()[1:],
            np.where(aberrant, np.nan, v),
            ligne["equipe"],
        )
    stats = pd.DataFrame(lignes).sort_values(
        ["equipe", "distance_m"], ascending=[True, False]
    )
    stats.to_csv(sortie_csv, index=False)

    # Affichage
    pd.set_option("display.width", 200)
    colonnes = (
        [
            "id",
            "equipe",
            "duree_s",
            "distance_m",
            "vitesse_moy_kmh",
            "vitesse_max_kmh",
            "sprints",
        ]
        + [f"m_{z}" for z, _, _ in ZONES]
        + ["aberrant_s", "pic_retire_kmh", "suspecte"]
    )
    print(
        f"fps : {fps:.2f}   vitesse max plausible : {vmax:.0f} km/h   (zones en km/h : "
        + ", ".join(f"{z} {b}-{h}" for z, b, h in ZONES)
        + ")\n"
    )
    print(stats[colonnes].to_string(index=False))
    suspectes = stats.loc[stats["suspecte"], "id"].tolist()
    print(
        f"\nInstants aberrants retirés (> {vmax:.0f} km/h, ± {MARGE_S} s) : "
        f"{stats['aberrant_s'].sum():.1f} s au total, sur {int((stats['aberrant_s'] > 0).sum())} pistes"
    )
    print(
        f"Pistes suspectes (> {PART_ABERRANTE_MAX:.0%} aberrante) : {suspectes or 'aucune'}"
    )
    print("\nPar équipe (pistes non suspectes) :")
    ok = stats[~stats["suspecte"]]
    for eq, g in ok.groupby("equipe"):
        # Distance « par minute » : comparable entre pistes de durées différentes
        print(
            f"  {eq:<8} {len(g):2d} pistes  distance totale {g['distance_m'].sum():6.1f} m   "
            f"{g['distance_m'].sum() / g['duree_s'].sum() * 60:5.1f} m/min par joueur   "
            f"vitesse max {g['vitesse_max_kmh'].max():4.1f} km/h"
        )

    # Graphiques : distance par piste (barres) + vitesse dans le temps des 3 plus rapides
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    couleurs = [COULEURS.get(e, "tab:gray") for e in stats["equipe"]]
    a.bar(
        [str(i) for i in stats["id"]],
        stats["distance_m"],
        color=couleurs,
        edgecolor="black",
    )
    a.set_xlabel("ID de la piste")
    a.set_ylabel("distance parcourue (m)")
    a.set_title("Distance par piste (attention : durées de présence différentes)")
    for i in stats.nlargest(3, "vitesse_max_kmh")["id"]:
        t, v, eq = courbes[i]
        b.plot(t, v, label=f"ID {i} ({eq})", lw=1.5)
    for _, bas, _ in ZONES[1:]:
        b.axhline(bas, color="0.7", ls="--", lw=0.8)
    b.set_xlabel("temps (s)")
    b.set_ylabel("vitesse (km/h)")
    b.axhline(vmax, color="black", lw=1)
    b.set_title(
        f"Vitesse des 3 pistes les plus rapides (trous = pics > {vmax:.0f} km/h retirés)"
    )
    b.legend()
    fig.tight_layout()
    fig.savefig(sortie_img, dpi=90)
    print(f"\nCSV      : {sortie_csv}")
    print(f"Graphique : {sortie_img}")


if __name__ == "__main__":
    main()
