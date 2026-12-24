"""Phase 6.3 : qui a le ballon ? Possession par équipe et passes.

Principe :
  1. À chaque image où l'on connaît la position du ballon (en mètres), on cherche le joueur
     le plus PROCHE. S'il est à moins de DISTANCE_MAX_M, c'est lui qui a le ballon ;
     sinon le ballon est « libre » (en l'air, en train de rouler entre deux joueurs...).
  2. Anti-clignotement : un nouveau porteur n'est accepté que s'il garde le ballon au moins
     DUREE_MIN_S (sinon, quand deux joueurs se croisent, le porteur changerait 10 fois par seconde).
  3. Possession d'équipe = part du temps où un joueur de cette équipe a le ballon.
  4. Passe = le ballon passe d'un porteur A à un porteur B (avec éventuellement du « libre » entre).
     Même équipe -> passe réussie ; équipe adverse -> ballon perdu (interception / mauvaise passe).

Limite importante (à écrire dans le README) : l'homographie ne vaut que pour le SOL.
  Un ballon en l'air est projeté au mauvais endroit (trop loin de la caméra).
  On suppose donc que le ballon est au sol, ce qui est vrai la plupart du temps chez des enfants.

Entrée  : data/outputs/<video>_<tracker>_smooth.csv        (smooth_positions.py)
          data/outputs/<video>_<tracker>_stats_joueurs.csv (player_stats.py : pistes suspectes)
Sorties : data/outputs/<video>_<tracker>_possession.csv    (porteur à chaque image)
          data/outputs/<video>_<tracker>_passes.csv
          data/outputs/<video>_<tracker>_possession.jpg    (frise chronologique)

Utilisation :
    python src/possession.py video2_clip.mp4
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
DISTANCE_MAX_DEFAUT = 1.5   # m : ballon « dans les pieds » (+ marge pour l'erreur de calibration ~0,5 m)
DUREE_MIN_S = 0.2           # un porteur doit garder le ballon au moins 0,2 s
COULEURS = {"jaunes": "gold", "rouges": "tab:red", "libre": "0.85", "inconnu": "white"}


def lire_distance_max(chemin_config):
    if chemin_config.exists():
        config = yaml.safe_load(chemin_config.read_text(encoding="utf-8")) or {}
        d = (config.get("possession") or {}).get("distance_max_m")
        if d:
            return float(d)
    return DISTANCE_MAX_DEFAUT


def porteur_brut(ballon, joueurs, distance_max):
    """Pour chaque image où le ballon est connu : (id du joueur le plus proche, distance) ou -1."""
    resultat = {}
    par_image = dict(tuple(joueurs.groupby("image")))
    for _, b in ballon.iterrows():
        n = int(b["image"])
        j = par_image.get(n)
        if j is None or len(j) == 0:
            resultat[n] = (-1, np.nan)
            continue
        d = np.hypot(j["x_m"].to_numpy() - b["bx"], j["y_m"].to_numpy() - b["by"])
        k = int(np.argmin(d))
        resultat[n] = (int(j["id"].iloc[k]) if d[k] <= distance_max else -1, float(d[k]))
    return resultat


def anti_clignotement(sequence, min_images):
    """Supprime les possessions trop courtes : elles deviennent « libre » (-1)."""
    seq = np.array(sequence)
    sortie = seq.copy()
    debut = 0
    for k in range(1, len(seq) + 1):
        if k == len(seq) or seq[k] != seq[debut]:
            if seq[debut] >= 0 and (k - debut) < min_images:
                sortie[debut:k] = -1
            debut = k
    return sortie


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "video2_clip.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    stem = f"{Path(nom).stem}_{Path(tracker).stem}"
    sorties = RACINE / "data" / "outputs"
    entree = sorties / f"{stem}_smooth.csv"
    chemin_stats = sorties / f"{stem}_stats_joueurs.csv"
    if not entree.exists():
        sys.exit(f"Erreur : {entree} introuvable. Lance d'abord smooth_positions.py.")
    distance_max = lire_distance_max(RACINE / "configs" / f"{Path(nom).stem}.yaml")

    df = pd.read_csv(entree)
    fin = df.loc[df["image"].idxmax()]
    fps = fin["image"] / fin["temps_s"]
    n_images = int(df["image"].max()) + 1

    # Joueurs : on retire les pistes suspectes (6.2), leurs positions ne sont pas fiables
    suspectes = []
    if chemin_stats.exists():
        stats = pd.read_csv(chemin_stats)
        suspectes = stats.loc[stats["suspecte"], "id"].tolist()
    joueurs = df[(df["id"] >= 0) & ~df["id"].isin(suspectes)]
    equipe_de = joueurs.groupby("id")["equipe"].first().to_dict()

    # Ballon : position brute quand elle existe (le ballon va vite : le lissage l'abîmerait),
    # sinon la position interpolée (trou court comblé en 6.1)
    ballon = df[df["id"] == -1].copy()
    if ballon.empty:
        sys.exit("Erreur : aucun ballon dans le CSV.")
    ballon["bx"] = ballon["x_m_brut"].fillna(ballon["x_m"])
    ballon["by"] = ballon["y_m_brut"].fillna(ballon["y_m"])
    ballon = ballon.dropna(subset=["bx", "by"])

    # 1. Joueur le plus proche, image par image
    brut = porteur_brut(ballon, joueurs, distance_max)
    porteur = np.full(n_images, -2)                       # -2 = ballon non vu sur cette image
    distance = np.full(n_images, np.nan)
    for n, (i, d) in brut.items():
        porteur[n], distance[n] = i, d

    # 2. Anti-clignotement (seulement sur les images où le ballon est vu)
    vu = porteur != -2
    porteur[vu] = anti_clignotement(porteur[vu], int(round(DUREE_MIN_S * fps)))

    def equipe(i):
        return "inconnu" if i == -2 else "libre" if i == -1 else equipe_de.get(i, "?")

    poss = pd.DataFrame({"image": np.arange(n_images), "temps_s": np.arange(n_images) / fps,
                         "porteur": porteur, "equipe": [equipe(i) for i in porteur],
                         "distance_m": np.round(distance, 2)})
    poss.to_csv(sorties / f"{stem}_possession.csv", index=False)

    # 3. Possession d'équipe
    print(f"Ballon vu sur {vu.sum()}/{n_images} images ({vu.mean():.0%})   "
          f"distance max porteur : {distance_max} m   pistes suspectes exclues : {suspectes}")
    avec_porteur = poss[poss["porteur"] >= 0]
    print(f"Ballon contrôlé par un joueur : {len(avec_porteur)} images, libre : {(poss['porteur'] == -1).sum()}")
    print("\nPossession (part du temps où l'équipe a le ballon) :")
    for eq, nb in avec_porteur["equipe"].value_counts().items():
        print(f"  {eq:<8} {nb / len(avec_porteur):6.1%}   ({nb / fps:.1f} s)")

    # Séquences : porteurs successifs
    sequences = []
    for i, g in avec_porteur.groupby((avec_porteur["porteur"] != avec_porteur["porteur"].shift()).cumsum()):
        sequences.append((int(g["porteur"].iloc[0]), g["temps_s"].iloc[0], g["temps_s"].iloc[-1]))
    print("\nQui a eu le ballon (dans l'ordre) :")
    for i, t0, t1 in sequences:
        print(f"  {t0:5.1f} s -> {t1:5.1f} s   ID {i:4d} ({equipe_de.get(i, '?')})")

    # 4. Passes : changement de porteur
    passes = []
    for (a, _, fin_a), (b, debut_b, _) in zip(sequences, sequences[1:]):
        if a == b:
            continue                                   # même joueur qui reprend le ballon
        meme = equipe_de.get(a) == equipe_de.get(b)
        passes.append({"temps_s": round(fin_a, 2), "de": a, "vers": b,
                       "equipe_de": equipe_de.get(a), "equipe_vers": equipe_de.get(b),
                       "duree_s": round(debut_b - fin_a, 2),
                       "resultat": "passe reussie" if meme else "ballon perdu"})
    passes = pd.DataFrame(passes)
    passes.to_csv(sorties / f"{stem}_passes.csv", index=False)
    print("\nChangements de porteur :")
    if passes.empty:
        print("  aucun")
    else:
        print(passes.to_string(index=False))
        for eq, g in passes.groupby("equipe_de"):
            ok = (g["resultat"] == "passe reussie").sum()
            print(f"  {eq} : {ok} passes réussies sur {len(g)} tentatives")

    # Frise : couleur de l'équipe qui a le ballon, image par image
    fig, ax = plt.subplots(figsize=(14, 2.6))
    for k, eq in enumerate(poss["equipe"]):
        ax.axvspan(k / fps, (k + 1) / fps, color=COULEURS.get(eq, "tab:blue"), lw=0)
    for i, t0, t1 in sequences:
        if t1 - t0 > 0.6:
            ax.text((t0 + t1) / 2, 0.5, str(i), ha="center", va="center", fontsize=9)
    ax.set_yticks([])
    ax.set_xlim(0, n_images / fps)
    ax.set_xlabel("temps (s)   [jaune / rouge = équipe qui a le ballon, gris = libre, blanc = ballon non vu]")
    ax.set_title("Possession du ballon (numéros = ID du porteur)")
    fig.tight_layout()
    fig.savefig(sorties / f"{stem}_possession.jpg", dpi=90)
    print(f"\nCSV      : {sorties / f'{stem}_possession.csv'}  et  {stem}_passes.csv")
    print(f"Frise    : {sorties / f'{stem}_possession.jpg'}")


if __name__ == "__main__":
    main()
