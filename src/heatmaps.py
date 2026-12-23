"""Phase 6.4 : heatmaps (cartes de chaleur) : OÙ chaque joueur / équipe a passé son temps.

Principe :
  1. On découpe le terrain en petites cases de CASE_M × CASE_M mètres (une grille).
  2. Chaque image, chaque joueur ajoute 1/fps seconde dans la case où il se trouve.
     -> chaque case contient un TEMPS (secondes passées là).
  3. On adoucit (flou gaussien) : un joueur n'occupe pas une case exacte, il occupe une ZONE.
     Sans flou, on verrait des petits points isolés difficiles à lire.
  4. On dessine la grille en couleurs (froid = peu de temps, chaud = beaucoup) par-dessus
     les lignes du terrain.

Bonus : « positions moyennes » = le point médian de chaque joueur. Ça montre la FORME
  de l'équipe (qui joue devant, derrière, à gauche, à droite).

Entrées : data/outputs/<video>_<tracker>_smooth.csv        (smooth_positions.py)
          data/outputs/<video>_<tracker>_stats_joueurs.csv (player_stats.py : pistes suspectes)
          configs/<video>.yaml                             (lignes du terrain)
Sorties : data/outputs/<video>_<tracker>_heatmap_equipes.jpg
          data/outputs/<video>_<tracker>_heatmap_joueurs.jpg
          data/outputs/<video>_<tracker>_positions_moyennes.jpg

Utilisation :
    python src/heatmaps.py video2_clip.mp4
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter

from calibrate import lignes_terrain

RACINE = Path(__file__).resolve().parent.parent
CASE_M = 0.5               # taille d'une case de la grille (mètres)
FLOU_M = 1.5               # rayon du flou (mètres) : la « zone » d'un joueur
MARGE_M = 3
DUREE_MIN_JOUEUR_S = 5.0   # heatmap individuelle seulement si le joueur est vu au moins 5 s
CARTES = {"jaunes": "YlOrBr", "rouges": "Reds"}
COULEURS = {"jaunes": "gold", "rouges": "tab:red"}


def zone(t, positions):
    """Zone dessinée (mètres) : lignes du terrain + positions des joueurs (1-99 %)."""
    tous = np.concatenate(lignes_terrain(t))
    bas, haut = np.nanpercentile(positions, [1, 99], axis=0)
    tous = np.vstack([tous, bas, haut])
    return tous.min(axis=0) - MARGE_M, tous.max(axis=0) + MARGE_M


def grille_temps(x, y, mini, maxi, fps):
    """Temps passé (s) dans chaque case, puis flou. Lignes = x (depuis la ligne de but), colonnes = y."""
    bords_x = np.arange(mini[0], maxi[0] + CASE_M, CASE_M)
    bords_y = np.arange(mini[1], maxi[1] + CASE_M, CASE_M)
    h, _, _ = np.histogram2d(x, y, bins=[bords_x, bords_y])
    return gaussian_filter(h / fps, sigma=FLOU_M / CASE_M)


def dessiner_terrain(ax, t, mini, maxi):
    """Lignes du terrain vues de dessus, but en haut (comme pitch_view.py)."""
    for ligne in lignes_terrain(t):
        ax.plot(ligne[:, 1], ligne[:, 0], color="white", lw=1.5, zorder=3)
    ax.set_xlim(mini[1], maxi[1])
    ax.set_ylim(maxi[0], mini[0])                     # x vers le bas : but en haut
    ax.set_aspect("equal")
    ax.set_facecolor("#2e6b2e")
    ax.set_xticks([])
    ax.set_yticks([])


def heatmap(ax, t, g, mini, maxi, fps, carte, titre):
    dessiner_terrain(ax, t, mini, maxi)
    h = grille_temps(g["x_m"].to_numpy(), g["y_m"].to_numpy(), mini, maxi, fps)
    h = np.ma.masked_less(h, h.max() * 0.05)          # cases quasi vides : transparentes
    im = ax.imshow(h, extent=(mini[1], maxi[1], maxi[0], mini[0]), cmap=carte, alpha=0.85,
                   origin="upper", interpolation="bilinear")
    ax.set_title(titre, fontsize=10)
    return im


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    stem_video = Path(nom).stem
    stem = f"{stem_video}_{Path(tracker).stem}"
    sorties = RACINE / "data" / "outputs"
    entree = sorties / f"{stem}_smooth.csv"
    chemin_stats = sorties / f"{stem}_stats_joueurs.csv"
    chemin_config = RACINE / "configs" / f"{stem_video}.yaml"
    for chemin, script in [(entree, "smooth_positions.py"), (chemin_config, "calibrate.py")]:
        if not chemin.exists():
            sys.exit(f"Erreur : {chemin} introuvable. Lance d'abord {script}.")
    t = yaml.safe_load(chemin_config.read_text(encoding="utf-8"))["terrain"]

    df = pd.read_csv(entree)
    fin = df.loc[df["image"].idxmax()]
    fps = fin["image"] / fin["temps_s"]
    suspectes = []
    if chemin_stats.exists():
        stats = pd.read_csv(chemin_stats)
        suspectes = stats.loc[stats["suspecte"], "id"].tolist()
    joueurs = df[(df["id"] >= 0) & ~df["id"].isin(suspectes)].dropna(subset=["x_m", "y_m"])
    mini, maxi = zone(t, joueurs[["x_m", "y_m"]].to_numpy())
    equipes = sorted(joueurs["equipe"].unique())
    print(f"Pistes utilisées : {joueurs['id'].nunique()}  (suspectes exclues : {suspectes})")

    # 1. Une heatmap par équipe
    fig, axes = plt.subplots(1, len(equipes), figsize=(6 * len(equipes), 6))
    for ax, eq in zip(np.atleast_1d(axes), equipes):
        g = joueurs[joueurs["equipe"] == eq]
        im = heatmap(ax, t, g, mini, maxi, fps, CARTES.get(eq, "viridis"),
                     f"{eq} : {g['id'].nunique()} pistes, {len(g) / fps:.0f} s de présence cumulée")
        fig.colorbar(im, ax=ax, shrink=0.7, label="temps passé (s, lissé)")
    fig.suptitle("Heatmaps par équipe (but en haut)")
    fig.tight_layout()
    fig.savefig(sorties / f"{stem}_heatmap_equipes.jpg", dpi=90)
    plt.close(fig)

    # 2. Une heatmap par joueur vu assez longtemps
    duree = joueurs.groupby("id").size() / fps
    ids = duree[duree >= DUREE_MIN_JOUEUR_S].sort_values(ascending=False).index
    if len(ids):
        cols = min(5, len(ids))
        rangs = int(np.ceil(len(ids) / cols))
        fig, axes = plt.subplots(rangs, cols, figsize=(3.6 * cols, 3.8 * rangs), squeeze=False)
        for ax, i in zip(axes.ravel(), ids):
            g = joueurs[joueurs["id"] == i]
            eq = g["equipe"].iloc[0]
            heatmap(ax, t, g, mini, maxi, fps, CARTES.get(eq, "viridis"), f"ID {int(i)} ({eq}, {duree[i]:.0f} s)")
        for ax in axes.ravel()[len(ids):]:
            ax.axis("off")
        fig.suptitle(f"Heatmaps individuelles (pistes vues au moins {DUREE_MIN_JOUEUR_S:.0f} s)")
        fig.tight_layout()
        fig.savefig(sorties / f"{stem}_heatmap_joueurs.jpg", dpi=80)
        plt.close(fig)

    # 3. Positions moyennes (médianes) : la forme de chaque équipe
    fig, ax = plt.subplots(figsize=(7, 7))
    dessiner_terrain(ax, t, mini, maxi)
    print("\nPosition médiane (x = distance à la ligne de but, y = le long de la ligne) :")
    for i, g in joueurs.groupby("id"):
        eq = g["equipe"].iloc[0]
        mx, my = g["x_m"].median(), g["y_m"].median()
        taille = 60 + 25 * len(g) / fps                   # plus gros = vu plus longtemps
        ax.scatter(my, mx, s=taille, color=COULEURS.get(eq, "tab:blue"), edgecolor="black", zorder=3)
        ax.annotate(str(int(i)), (my, mx), color="white", fontsize=8, ha="center", va="center", zorder=4)
        print(f"  ID {int(i):4d} ({eq:<7}) x = {mx:5.1f} m  y = {my:6.1f} m")
    ax.set_title("Positions médianes (taille = temps de présence)")
    fig.tight_layout()
    fig.savefig(sorties / f"{stem}_positions_moyennes.jpg", dpi=90)
    plt.close(fig)

    print("\nPar équipe, position moyenne du « bloc » :")
    for eq, g in joueurs.groupby("equipe"):
        print(f"  {eq:<8} x = {g['x_m'].mean():5.1f} m de la ligne de but   "
              f"étendue en largeur (10-90 %) : {np.percentile(g['y_m'], 90) - np.percentile(g['y_m'], 10):4.1f} m")
    print(f"\nImages : {stem}_heatmap_equipes.jpg, {stem}_heatmap_joueurs.jpg, "
          f"{stem}_positions_moyennes.jpg  (dans {sorties})")


if __name__ == "__main__":
    main()
