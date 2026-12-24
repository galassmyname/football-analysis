"""Recolle les pistes coupées (« track stitching ») après le tracking.

Quand check_id_switches.trouver_paires() juge qu'un nouvel ID est en réalité
un joueur déjà suivi (verdict « C probable »), on lui redonne son ancien numéro.
Les chaînes sont gérées : si 57 -> 173 -> 328 -> 375, les quatre deviennent 57.

Entrée  : data/outputs/<video>_<tracker>.csv          (produit par track_video.py)
Sorties : data/outputs/<video>_<tracker>_stitched.csv (colonne id corrigée + id_origine)
          data/outputs/<video>_<tracker>_stitched.mp4 (vidéo avec les ID corrigés)

Utilisation :
    python src/stitch_tracks.py test_clip_1080p.mp4 bytetrack.yaml
"""
import sys
from pathlib import Path

import cv2
import pandas as pd

from check_id_switches import CLASSE_PERSONNE, trouver_paires

RACINE = Path(__file__).resolve().parent.parent
CLASSE_BALLON = 32


def id_racine(i, parent):
    """Remonte la chaîne nouveau -> ancien jusqu'au tout premier ID."""
    while i in parent:
        i = parent[i]
    return i


def personnes_longues(df, fps):
    """Nombre d'IDs de personnes présents au moins 1 s."""
    pers = df[df["classe"] == CLASSE_PERSONNE]
    return int((pers.groupby("id").size() >= fps).sum())


def dessiner_video(video, sortie, df):
    """Réécrit la vidéo avec les boîtes et les ID corrigés (sans relancer YOLO)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    taille = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(sortie), cv2.VideoWriter_fourcc(*"mp4v"), fps, taille)
    if not writer.isOpened():
        cap.release()
        sys.exit(f"Erreur : impossible de créer la vidéo : {sortie}")

    par_image = dict(tuple(df.groupby("image")))   # numéro d'image -> lignes de cette image
    n = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if n in par_image:
                for _, l in par_image[n].iterrows():
                    x1, y1, x2, y2 = int(l["x1"]), int(l["y1"]), int(l["x2"]), int(l["y2"])
                    if l["classe"] == CLASSE_BALLON:
                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        continue
                    # Orange si l'ID a été corrigé par le recollage, bleu sinon
                    couleur = (0, 140, 255) if l["id"] != l["id_origine"] else (255, 80, 0)
                    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
                    cv2.putText(image, f"id:{int(l['id'])}", (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)
            writer.write(image)
            n += 1
    finally:
        cap.release()
        writer.release()


def main():
    nom = sys.argv[1] if len(sys.argv) > 1 else "test_clip_1080p.mp4"
    tracker = sys.argv[2] if len(sys.argv) > 2 else "bytetrack.yaml"
    video = RACINE / "data" / "videos" / nom
    stem = f"{Path(nom).stem}_{Path(tracker).stem}"
    chemin_csv = RACINE / "data" / "outputs" / f"{stem}.csv"
    sortie_csv = RACINE / "data" / "outputs" / f"{stem}_stitched.csv"
    sortie_video = RACINE / "data" / "outputs" / f"{stem}_stitched.mp4"

    if not chemin_csv.exists():
        sys.exit(f"Erreur : {chemin_csv} introuvable. Lance d'abord track_video.py.")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Erreur : impossible d'ouvrir la vidéo : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    df = pd.read_csv(chemin_csv)
    try:
        paires, _ = trouver_paires(df, cap, fps)
    finally:
        cap.release()

    # Phase 8.4 : jamais de recollage entre deux plans différents (une coupure TV sépare tout)
    if "plan" in df.columns:
        plan_de = df.groupby("id")["plan"].first()
        avant_filtre = len(paires)
        paires = [p for p in paires if plan_de.get(p["ancien"]) == plan_de.get(p["nouveau"])]
        print(f"Paires entre deux plans différents, refusées : {avant_filtre - len(paires)}")

    # 1. On ne recolle que les paires jugées « C probable »
    parent = {p["nouveau"]: p["ancien"] for p in paires if p["verdict"] == "C probable"}
    ignorees = [p for p in paires if p["verdict"] != "C probable"]

    # 2. Nouvelle colonne id : chaque ID remplacé par la racine de sa chaîne
    df["id_origine"] = df["id"]
    df["id"] = df["id"].map(lambda i: id_racine(int(i), parent))
    df.to_csv(sortie_csv, index=False)

    # 3. Bilan avant / après
    avant = personnes_longues(df.assign(id=df["id_origine"]), fps)
    apres = personnes_longues(df, fps)
    print(f"Paires recollées : {len(parent)}")
    for nouveau, ancien in sorted(parent.items(), key=lambda x: x[1]):
        print(f"  {nouveau} -> {id_racine(nouveau, parent)}")
    if ignorees:
        print(f"Paires NON recollées (à vérifier) : "
              + ", ".join(f"{p['ancien']}->{p['nouveau']}" for p in ignorees))
    print(f"Personnes suivies au moins 1 s : {avant} avant -> {apres} après")
    print(f"CSV corrigé : {sortie_csv}")

    # 4. Vidéo de contrôle avec les ID corrigés
    print("Écriture de la vidéo de contrôle...")
    dessiner_video(video, sortie_video, df)
    print(f"Vidéo corrigée : {sortie_video}  (boîtes orange = ID recollé)")


if __name__ == "__main__":
    main()
