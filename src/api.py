"""Phase 7.1 : serveur web (API) qui pilote tout le pipeline.

Pourquoi une API ?
  Jusqu'ici, on lançait les scripts un par un dans le terminal. L'API permet à une PAGE WEB
  (Phase 7.2, React) de faire la même chose avec des boutons : déposer une vidéo, cliquer
  les repères, lancer l'analyse, afficher les résultats.

  Page web (navigateur)  --- requête HTTP --->  API (ce fichier)  --- lance --->  nos scripts
                         <--- réponse JSON ---                    <--- CSV, images ---

Le déroulé, côté utilisateur :
  1. POST /api/videos                       déposer une vidéo
  2. POST /api/videos/{nom}/etape1          détection, tracking, recollage, équipes, filtre terrain
     GET  /api/jobs/{id}                    suivre l'avancement (le calcul prend des minutes)
  3. GET  /api/videos/{nom}/groupes         mosaïques des groupes de maillots
     POST /api/videos/{nom}/equipes         l'utilisateur dit « groupe 0 = jaunes »…
  4. GET  /api/videos/{nom}/image/{n}       une image de la vidéo, pour cliquer dessus
     GET  /api/videos/{nom}/reperes         liste des repères à cliquer (et leur position en mètres)
     POST /api/videos/{nom}/calibration     les clics -> homographie + erreur de chaque repère
  5. POST /api/videos/{nom}/etape2          homographies, mètres, lissage, stats, possession, heatmaps
  6. GET  /api/videos/{nom}/resultats       tout ce qu'il faut afficher (JSON + adresses des images)

Choix technique : chaque étape lance NOTRE script existant dans un sous-processus
  (exactement comme dans le terminal). Avantages : aucun code dupliqué, et si un script plante,
  le serveur, lui, continue de tourner et renvoie le message d'erreur.

Lancement :
    python -m uvicorn api:app --app-dir src --reload
    puis ouvrir http://127.0.0.1:8000/docs  (page de test automatique de FastAPI)
"""
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from calibrate import (CONFIGS_PAR_DEFAUT, calculer_homographie, dessiner_lignes_sur_image,
                       lire_config, reperes_terrain)

RACINE = Path(__file__).resolve().parent.parent
SRC = RACINE / "src"
VIDEOS = RACINE / "data" / "videos"
SORTIES = RACINE / "data" / "outputs"
CONFIGS = RACINE / "configs"
TRACKER = "bytetrack.yaml"
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
NOM_VALIDE = re.compile(r"^[\w\-. ]+$")       # lettres, chiffres, _ - . espace : pas de « ../ »

# Les 2 parties du pipeline. Entre les deux, l'utilisateur nomme les équipes et calibre.
# (titre affiché, script, arguments après le nom de la vidéo) : comme dans le terminal
ETAPE1 = [("Détection + tracking", "track_video.py", [TRACKER]),
          ("Recollage des IDs", "stitch_tracks.py", [TRACKER]),
          ("Équipes (couleur des maillots)", "assign_teams.py", [TRACKER, "{k}"]),
          ("Filtre terrain", "filter_pitch.py", [TRACKER])]
ETAPE2 = [("Suivi de la caméra", "propagate_homography.py", ["{image}", TRACKER]),
          ("Positions en mètres", "pitch_view.py", [TRACKER]),
          ("Lissage", "smooth_positions.py", [TRACKER]),
          ("Distances et vitesses", "player_stats.py", [TRACKER]),
          ("Possession", "possession.py", [TRACKER]),
          ("Heatmaps", "heatmaps.py", [TRACKER])]

app = FastAPI(title="Football Analysis API")
# CORS : autorise la page React (servie sur un autre port pendant le développement) à appeler l'API
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
SORTIES.mkdir(parents=True, exist_ok=True)
app.mount("/fichiers", StaticFiles(directory=str(SORTIES)), name="fichiers")   # images, vidéos, CSV

JOBS = {}                      # id -> état d'un calcul en cours (en mémoire : perdu si on redémarre)
VERROU = threading.Lock()


# ---------------------------------------------------------------- outils
def verifier_nom(nom):
    """Refuse les noms dangereux (ex. « ../../secret ») et les vidéos inconnues."""
    if not NOM_VALIDE.match(nom) or not (VIDEOS / nom).is_file():
        raise HTTPException(404, f"Vidéo inconnue : {nom}")
    return VIDEOS / nom


def infos_video(chemin):
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        raise HTTPException(400, "Fichier illisible par OpenCV (format vidéo non supporté ?)")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    infos = {"nom": chemin.name, "fps": round(fps, 2), "images": n,
             "largeur": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             "hauteur": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
             "duree_s": round(n / fps, 1) if fps else None}
    cap.release()
    return infos


def url(chemin):
    """Adresse web d'un fichier de data/outputs (ou None s'il n'existe pas)."""
    return f"/fichiers/{chemin.relative_to(SORTIES).as_posix()}" if chemin.exists() else None


def lire_yaml(chemin):
    return yaml.safe_load(chemin.read_text(encoding="utf-8")) or {} if chemin.exists() else {}


def lancer(nom, etapes, params):
    """Démarre les scripts l'un après l'autre dans un fil d'exécution séparé. Renvoie l'id du job."""
    id_job = uuid.uuid4().hex[:8]

    def travail():
        job = JOBS[id_job]
        for titre, script, args in etapes:
            job["etape"] = titre
            commande = [sys.executable, str(SRC / script), nom] + [a.format(**params) for a in args]
            # PYTHONIOENCODING : sous Windows, sans ça, un print avec accent peut planter le script
            res = subprocess.run(commande, cwd=RACINE, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace",
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            sortie = (res.stdout + res.stderr).strip().splitlines()
            job["journal"].append({"etape": titre, "code": res.returncode, "sortie": sortie[-30:]})
            if res.returncode != 0:
                job["statut"] = "erreur"
                return
            job["fait"] += 1
        job["statut"] = "termine"
        job["etape"] = None

    with VERROU:
        if any(j["video"] == nom and j["statut"] == "en_cours" for j in JOBS.values()):
            raise HTTPException(409, "Un calcul est déjà en cours pour cette vidéo.")
        JOBS[id_job] = {"id": id_job, "video": nom, "statut": "en_cours", "etape": None,
                        "fait": 0, "total": len(etapes), "journal": []}
        threading.Thread(target=travail, daemon=True).start()
    return id_job


# ---------------------------------------------------------------- vidéos
@app.get("/api/videos")
def liste_videos():
    return [p.name for p in sorted(VIDEOS.glob("*")) if p.suffix.lower() in EXTENSIONS]


@app.post("/api/videos")
async def deposer_video(fichier: UploadFile = File(...)):
    nom = Path(fichier.filename or "").name
    if Path(nom).suffix.lower() not in EXTENSIONS or not NOM_VALIDE.match(nom):
        raise HTTPException(400, f"Fichier refusé : il faut une vidéo ({', '.join(sorted(EXTENSIONS))}).")
    VIDEOS.mkdir(parents=True, exist_ok=True)
    chemin = VIDEOS / nom
    with open(chemin, "wb") as f:
        while morceau := await fichier.read(1024 * 1024):        # par morceaux de 1 Mo
            f.write(morceau)
    return infos_video(chemin)


@app.get("/api/videos/{nom}")
def etat_video(nom: str):
    """Infos + quelles étapes sont déjà faites (pour que la page sache où reprendre)."""
    infos = infos_video(verifier_nom(nom))
    stem, s = Path(nom).stem, f"{Path(nom).stem}_{Path(TRACKER).stem}"
    infos["etapes_faites"] = {
        "etape1": (SORTIES / f"{s}_pitch.csv").exists(),
        "equipes": "equipes" in lire_yaml(CONFIGS / f"{stem}.yaml"),
        "calibration": sorted(int(p.stem.rsplit("_", 1)[1]) for p in CONFIGS.glob(f"{stem}_calibration_*.json")),
        "etape2": (SORTIES / f"{s}_stats_joueurs.csv").exists(),
    }
    return infos


@app.get("/api/videos/{nom}/image/{n}")
def image(nom: str, n: int):
    """Une image de la vidéo en JPEG (pour l'afficher et cliquer dessus)."""
    cap = cv2.VideoCapture(str(verifier_nom(nom)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, f"Image {n} introuvable.")
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
                    media_type="image/jpeg")


# ---------------------------------------------------------------- étape 1 et équipes
class ParamsEtape1(BaseModel):
    k: int = 4                                   # nombre de groupes de couleurs


@app.post("/api/videos/{nom}/etape1")
def etape1(nom: str, params: ParamsEtape1):
    verifier_nom(nom)
    return {"job": lancer(nom, ETAPE1, {"k": params.k})}


@app.get("/api/jobs/{id_job}")
def job(id_job: str):
    if id_job not in JOBS:
        raise HTTPException(404, "Job inconnu (le serveur a peut-être redémarré).")
    return JOBS[id_job]


@app.get("/api/videos/{nom}/groupes")
def groupes(nom: str):
    """Mosaïques des groupes de maillots produites par assign_teams.py, à nommer par l'utilisateur."""
    verifier_nom(nom)
    dossier = SORTIES / f"{Path(nom).stem}_{Path(TRACKER).stem}_teams"
    images = sorted(dossier.glob("groupe_*.jpg"))
    if not images:
        raise HTTPException(404, "Pas encore de groupes : lance d'abord l'étape 1.")
    return [{"groupe": int(p.stem.split("_")[1]), "image": url(p)} for p in images]


class Equipes(BaseModel):
    equipes: dict[str, list[int]]               # ex. {"jaunes": [0], "rouges": [1, 3], "ignorer": [2]}
    vitesse_max_kmh: float = 36


@app.post("/api/videos/{nom}/equipes")
def nommer_equipes(nom: str, e: Equipes):
    verifier_nom(nom)
    chemin = CONFIGS / f"{Path(nom).stem}.yaml"
    config = lire_yaml(chemin)
    if "terrain" not in config:
        raise HTTPException(400, "Choisis d'abord le modèle de terrain (GET .../reperes).")
    vus = [g for liste in e.equipes.values() for g in liste]
    if len(vus) != len(set(vus)):
        raise HTTPException(400, "Un groupe est dans 2 équipes.")
    config["equipes"] = e.equipes
    config["joueurs"] = {"vitesse_max_kmh": e.vitesse_max_kmh}
    chemin.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config


# ---------------------------------------------------------------- calibration
@app.get("/api/modeles")
def modeles():
    return list(CONFIGS_PAR_DEFAUT)


@app.get("/api/videos/{nom}/reperes")
def reperes(nom: str, modele: str = "surface_11"):
    """Repères à cliquer et leur position réelle (m). Crée la config de la vidéo si besoin."""
    verifier_nom(nom)
    if modele not in CONFIGS_PAR_DEFAUT:
        raise HTTPException(400, f"Modèle inconnu. Choix : {list(CONFIGS_PAR_DEFAUT)}")
    CONFIGS.mkdir(parents=True, exist_ok=True)
    t = lire_config(CONFIGS / f"{Path(nom).stem}.yaml", modele)
    return {"modele": t.get("modele"), "reperes": {n: list(map(float, p)) for n, p in reperes_terrain(t).items()}}


class Calibration(BaseModel):
    image: int
    points: dict[str, list[float]]               # nom du repère -> [x, y] en pixels de l'image d'origine


@app.post("/api/videos/{nom}/calibration")
def calibrer(nom: str, c: Calibration):
    video = verifier_nom(nom)
    stem = Path(nom).stem
    chemin_config = CONFIGS / f"{stem}.yaml"
    if not chemin_config.exists():
        raise HTTPException(400, "Config absente : appelle d'abord GET .../reperes.")
    t = lire_yaml(chemin_config)["terrain"]
    connus = reperes_terrain(t)
    inconnus = [n for n in c.points if n not in connus]
    if inconnus:
        raise HTTPException(400, f"Repères inconnus : {inconnus}")
    if len(c.points) < 4:
        raise HTTPException(400, f"{len(c.points)} repère(s) : il en faut au moins 4 (5+ pour vérifier).")
    noms = list(c.points)
    try:
        H, erreurs = calculer_homographie([c.points[n] for n in noms], [connus[n] for n in noms])
    except ValueError as err:
        raise HTTPException(400, str(err))
    (CONFIGS / f"{stem}_calibration_{c.image:03d}.json").write_text(json.dumps({
        "video": nom, "image": c.image, "H_image_vers_terrain": H.tolist(), "points": c.points,
        "erreur_moyenne_m": float(erreurs.mean()), "dimensions_estimees": bool(t.get("dimensions_estimees")),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    # Image de contrôle : les lignes du terrain redessinées avec l'homographie trouvée
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, c.image)
    ok, img = cap.read()
    cap.release()
    controle = None
    if ok:
        dossier = SORTIES / f"{stem}_calibration"
        dossier.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dossier / f"lignes_{c.image:03d}.jpg"), dessiner_lignes_sur_image(img, H, t))
        controle = url(dossier / f"lignes_{c.image:03d}.jpg")
    return {"erreurs_m": {n: round(float(e), 3) for n, e in zip(noms, erreurs)},
            "erreur_moyenne_m": round(float(erreurs.mean()), 3),
            "verifiable": len(noms) > 4, "controle": controle}


# ---------------------------------------------------------------- étape 2 et résultats
class ParamsEtape2(BaseModel):
    image: int                                   # image calibrée à partir de laquelle on propage


@app.post("/api/videos/{nom}/etape2")
def etape2(nom: str, params: ParamsEtape2):
    verifier_nom(nom)
    stem = Path(nom).stem
    if not (CONFIGS / f"{stem}_calibration_{params.image:03d}.json").exists():
        raise HTTPException(400, f"L'image {params.image} n'est pas calibrée.")
    if "equipes" not in lire_yaml(CONFIGS / f"{stem}.yaml"):
        raise HTTPException(400, "Nomme d'abord les équipes (POST .../equipes).")
    return {"job": lancer(nom, ETAPE2, {"image": params.image})}


@app.get("/api/videos/{nom}/resultats")
def resultats(nom: str):
    verifier_nom(nom)
    s = f"{Path(nom).stem}_{Path(TRACKER).stem}"
    chemin_stats = SORTIES / f"{s}_stats_joueurs.csv"
    if not chemin_stats.exists():
        raise HTTPException(404, "Pas encore de résultats : lance l'étape 2.")
    stats = pd.read_csv(chemin_stats)
    ok = stats[~stats["suspecte"]]
    equipes = [{"equipe": eq, "pistes": int(len(g)), "distance_m": round(float(g["distance_m"].sum()), 1),
                "m_par_min": round(float(g["distance_m"].sum() / g["duree_s"].sum() * 60), 1),
                "vitesse_max_kmh": float(g["vitesse_max_kmh"].max())}
               for eq, g in ok.groupby("equipe")]
    possession = {}
    chemin_poss = SORTIES / f"{s}_possession.csv"
    if chemin_poss.exists():
        p = pd.read_csv(chemin_poss)
        avec = p[p["porteur"] >= 0]
        possession = {"images_ballon_vu": int((p["porteur"] != -2).sum()), "images_total": len(p),
                      "images_porteur": int(len(avec)),
                      "par_equipe": (avec["equipe"].value_counts(normalize=True).round(3).to_dict()
                                     if len(avec) else {})}
    passes = []
    chemin_passes = SORTIES / f"{s}_passes.csv"
    if chemin_passes.exists() and chemin_passes.stat().st_size > 1:
        try:
            passes = pd.read_csv(chemin_passes).to_dict(orient="records")
        except pd.errors.EmptyDataError:
            passes = []
    images = {cle: url(SORTIES / f"{s}_{suffixe}") for cle, suffixe in [
        ("heatmap_equipes", "heatmap_equipes.jpg"), ("heatmap_joueurs", "heatmap_joueurs.jpg"),
        ("positions_moyennes", "positions_moyennes.jpg"), ("vitesses", "stats.jpg"),
        ("possession", "possession.jpg"), ("vue2d", "vue2d_web.mp4")]}
    return {"joueurs": json.loads(stats.to_json(orient="records")), "equipes": equipes,
            "possession": possession, "passes": passes, "images": images}
