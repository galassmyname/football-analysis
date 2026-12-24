"""Phase 6.1 : équipes définitives + positions LISSÉES, base de toutes les statistiques.

Pourquoi lisser ?
  La position de chaque joueur tremble un peu d'une image à l'autre (boîte YOLO qui
  « respire », petite erreur d'homographie) : environ ±0,3 m. Ça paraît rien, mais
  à 30 images par seconde ces zigzags s'additionnent : un joueur immobile
  « parcourrait » plusieurs mètres par seconde. Il faut donc enlever ce bruit AVANT
  de mesurer des distances.

Comment ?
  1. Médiane glissante sur 5 images : supprime les sauts isolés (une boîte ratée).
  2. Moyenne glissante sur 0,5 s : adoucit le tremblement restant.
  Un joueur ne peut pas changer de direction 30 fois par seconde : ce qui varie
  plus vite que ça est du bruit, pas du football.
  3. Petits trous (piste perdue moins de 0,5 s) : on relie en ligne droite (interpolation).

Équipes :
  Les groupes de la Phase 4 ne sont pas encore des équipes (ex. : rouges coupés en 2 groupes,
  entraîneurs dans un groupe à part). La correspondance groupe -> équipe se règle À LA MAIN
  dans configs/<video>.yaml, section « equipes ». Au 1er lancement, le script l'écrit pour
  toi (1 groupe = 1 équipe) : tu modifies, puis tu relances.

Entrée  : data/outputs/<video>_<tracker>_positions.csv  (pitch_view.py)
Sorties : data/outputs/<video>_<tracker>_smooth.csv     (positions lissées + équipe)
          data/outputs/<video>_<tracker>_smooth.jpg     (trajectoires brutes vs lissées)

Utilisation :
    python src/smooth_positions.py video2_clip.mp4
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # pas de fenêtre : on enregistre une image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parent.parent
CLASSE_PERSONNE = 0
CLASSE_BALLON = 32
FENETRE_MEDIANE = 5        # images
FENETRE_MOYENNE_S = 0.5    # secondes
TROU_MAX_S = 0.5           # on ne comble que les trous plus courts que ça
DUREE_MIN_S = 2.0          # pistes plus courtes : ignorées (fragments, têtes coupées...)
EQUIPE_IGNOREE = "ignorer" # nom spécial : ce groupe sort des statistiques (ex. entraîneurs)


def lire_equipes(chemin_config, groupes):
    """Lit {groupe: équipe} dans la config ; l'écrit (1 groupe = 1 équipe) si elle n'existe pas."""
    config = yaml.safe_load(chemin_config.read_text(encoding="utf-8")) or {}
    if "equipes" not in config:
        lignes = ["", "# Phase 6 : correspondance équipe -> groupes de la Phase 4 (à modifier).",
                  f"# Mets « {EQUIPE_IGNOREE} » pour les groupes à exclure des stats (entraîneurs, arbitres).",
                  "equipes:"]
        lignes += [f"  equipe_{g}: [{g}]" for g in groupes]
        with open(chemin_config, "a", encoding="utf-8") as f:
            f.write("\n".join(lignes) + "\n")
        print(f"Section « equipes » ajoutée à {chemin_config}")
        print("-> Ouvre ce fichier, regroupe les groupes en équipes (regarde les mosaïques de la Phase 4),")
        print("   puis relance ce script. Exemple :")
        print("   equipes:\n     rouges: [0, 3]\n     jaunes: [1]\n     ignorer: [2]")
        sys.exit(0)
    equipes = {}
    for nom, liste in config["equipes"].items():
        for g in liste:
            if g in equipes:
                sys.exit(f"Erreur : le groupe {g} est dans 2 équipes ({equipes[g]} et {nom}).")
            equipes[g] = nom
    oublies = [g for g in groupes if g not in equipes]
    if oublies:
        sys.exit(f"Erreur : groupes absents de la section « equipes » : {oublies}")
    return equipes


def lisser_piste(g, fps):
    """Une piste (un ID) : trous comblés puis lissage. Renvoie un DataFrame image par image."""
    g = g.sort_values("image").set_index("image")
    toutes = np.arange(g.index.min(), g.index.max() + 1)
    g = g.reindex(toutes)
    g["interpole"] = g["x_m"].isna()
    limite = int(TROU_MAX_S * fps)
    for c in ["x_m", "y_m"]:
        g[c + "_brut"] = g[c]
        g[c] = g[c].interpolate(limit=limite, limit_area="inside")
        fen = max(3, int(round(FENETRE_MOYENNE_S * fps)) | 1)        # impair, pour être centré
        g[c] = (g[c].rolling(FENETRE_MEDIANE, center=True, min_periods=1).median()
                    .rolling(fen, center=True, min_periods=1).mean())
    g = g[g["x_m"].notna()]                                           # trous trop longs : on coupe
    for c in ["id", "classe", "equipe"]:
        g[c] = g[c].ffill().bfill()
    g["temps_s"] = g.index / fps
    return g.reset_index()


def distance(x, y):
    """Somme des petits pas entre images consécutives (en mètres)."""
    return float(np.nansum(np.hypot(np.diff(x), np.diff(y))))


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    stem_video = Path(nom).stem
    stem = f"{stem_video}_{Path(tracker).stem}"
    sorties = RACINE / "data" / "outputs"
    entree = sorties / f"{stem}_positions.csv"
    chemin_config = RACINE / "configs" / f"{stem_video}.yaml"
    sortie_csv = sorties / f"{stem}_smooth.csv"
    sortie_img = sorties / f"{stem}_smooth.jpg"
    if not entree.exists():
        sys.exit(f"Erreur : {entree} introuvable. Lance d'abord pitch_view.py.")

    df = pd.read_csv(entree)
    fin = df.loc[df["image"].idxmax()]
    fps = fin["image"] / fin["temps_s"] if fin["temps_s"] > 0 else 30.0
    pers = df[(df["classe"] == CLASSE_PERSONNE) & ~df["objet"]].copy()
    equipes = lire_equipes(chemin_config, sorted(int(g) for g in pers["groupe"].unique()))
    pers["equipe"] = pers["groupe"].map(equipes)

    # Pistes gardées : pas dans une équipe « ignorer », et assez longues
    duree = pers.groupby("id")["image"].agg(lambda s: (s.max() - s.min() + 1) / fps)
    ignores = sorted(pers.loc[pers["equipe"] == EQUIPE_IGNOREE, "id"].unique())
    courts = sorted(i for i in duree.index if duree[i] < DUREE_MIN_S and i not in ignores)
    pers = pers[(pers["equipe"] != EQUIPE_IGNOREE) & ~pers["id"].isin(courts)]
    print(f"fps : {fps:.2f}")
    print(f"IDs ignorés (équipe « {EQUIPE_IGNOREE} ») : {[int(i) for i in ignores]}")
    print(f"IDs trop courts (< {DUREE_MIN_S} s) : {[int(i) for i in courts]}")

    # Ballon : même lissage, mais une seule « piste » (on prend la détection la plus sûre par image)
    ballon = df[df["classe"] == CLASSE_BALLON].copy()
    ballon["id"], ballon["equipe"] = -1, "ballon"

    pistes = [lisser_piste(g, fps) for _, g in pers.groupby("id")]
    if len(ballon):
        # Plusieurs « ballons » sur une image = fausses détections (ou plusieurs ballons à l'entraînement).
        # On garde la détection la plus sûre (conf la plus haute) de chaque image.
        if "conf" in ballon.columns:
            ballon = ballon.sort_values("conf", ascending=False)
        else:
            print("(Pas de colonne conf : relance pitch_view.py pour choisir le ballon le plus sûr)")
        multi = int((ballon.groupby("image").size() > 1).sum())
        print(f"Images avec plusieurs ballons détectés : {multi}")
        pistes.append(lisser_piste(ballon.drop_duplicates("image"), fps))
    lisse = pd.concat(pistes, ignore_index=True)
    lisse[["id", "classe"]] = lisse[["id", "classe"]].astype(int)
    colonnes = ["image", "temps_s", "id", "classe", "equipe", "x_m", "y_m", "x_m_brut", "y_m_brut", "interpole"]
    lisse[colonnes].to_csv(sortie_csv, index=False, float_format="%.3f")

    # Bilan : effet du lissage sur la distance parcourue (c'est là que le bruit fait le plus de dégâts)
    print(f"\nJoueurs gardés : {lisse.loc[lisse['id'] >= 0, 'id'].nunique()}")
    for nom_eq, g_eq in lisse[lisse["id"] >= 0].groupby("equipe"):
        print(f"  {nom_eq} : {sorted(int(i) for i in g_eq['id'].unique())}")
    print("\nDistance parcourue sur le clip : brute (avec bruit) -> lissée")
    print(f"  {'ID':>4}  {'équipe':<10} {'durée':>6}  {'brute':>8}  {'lissée':>8}")
    for i, g in lisse[lisse["id"] >= 0].groupby("id"):
        brut = g[~g["interpole"]]
        print(f"  {int(i):4d}  {g['equipe'].iloc[0]:<10} {len(g) / fps:5.1f}s  "
              f"{distance(brut['x_m_brut'], brut['y_m_brut']):7.1f} m  {distance(g['x_m'], g['y_m']):7.1f} m")
    print("(La brute est gonflée par le tremblement : c'est la lissée qu'on utilisera.)")

    # Contrôle visuel : trajectoires des 4 pistes les plus longues, brute (grise) et lissée (couleur)
    longues = lisse[lisse["id"] >= 0].groupby("id").size().nlargest(4).index
    fig, axes = plt.subplots(1, len(longues), figsize=(4 * len(longues), 4.5))
    for ax, i in zip(np.atleast_1d(axes), longues):
        g = lisse[lisse["id"] == i]
        ax.plot(g["y_m_brut"], g["x_m_brut"], color="0.6", lw=0.8, label="brute")
        ax.plot(g["y_m"], g["x_m"], color="tab:red", lw=2, label="lissée")
        ax.set_title(f"ID {int(i)} ({g['equipe'].iloc[0]})")
        ax.set_xlabel("y (m, le long de la ligne de but)")
        ax.set_ylabel("x (m, depuis la ligne de but)")
        ax.invert_yaxis()                                  # but en haut, comme la vue de dessus
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(sortie_img, dpi=90)
    print(f"\nCSV     : {sortie_csv}")
    print(f"Contrôle : {sortie_img}")


if __name__ == "__main__":
    main()
