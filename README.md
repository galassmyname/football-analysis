# Football Analysis

Analyse automatique de vidéos de matchs de football par Computer Vision.
Le projet vise à détecter et suivre les joueurs, les arbitres et le ballon, à séparer les deux équipes,
puis à produire des statistiques tactiques (distances parcourues, possession, heatmaps).

## Statut

En cours de développement : **Phase 1 (préparation) terminée**.

## Prérequis

- Python 3.11
- Git
- ffmpeg (optionnel, pour réduire la résolution des vidéos)

## Installation

```bash
git clone <url-du-depot>
cd football-analysis
python -m venv venv
source venv/Scripts/activate      # Git Bash sous Windows (Linux/macOS : source venv/bin/activate)
python -m pip install -r requirements.txt
```

## Utilisation

Placer une vidéo dans `data/videos/` (ce dossier n'est pas versionné).

```bash
python src/check_video.py                  # analyse data/videos/test_clip.mp4 par défaut
python src/check_video.py ma_video.mp4     # analyse une autre vidéo du dossier
```

Le script affiche la résolution, le nombre d'images par seconde, le nombre d'images et la durée.

## Structure du projet

```
src/         code source
tests/       tests
notebooks/   notebooks Google Colab (traitements GPU)
docs/        documentation
models/      poids des modèles (non versionnés)
data/        vidéos et résultats (non versionnés)
```

## Feuille de route

- [x] Phase 1 : préparation de l'environnement
- [ ] Phase 2 : détection (YOLO)
- [ ] Phase 3 : suivi des joueurs (tracking)
- [ ] Phase 4 : identification des équipes
- [ ] Phase 5 : projection sur un terrain 2D
- [ ] Phase 6 : statistiques
- [ ] Phase 7 : application web
