# ⚽ Football Analysis : analyse vidéo de football par vision par ordinateur

Pipeline Python qui transforme une vidéo de football en **données de jeu en mètres** :
détection des joueurs et du ballon, suivi image par image, équipes, position sur le terrain,
distances, vitesses, possession et heatmaps.

> Projet portfolio, réalisé sur un PC **sans GPU** (Windows 11, CPU Intel i7-8650U).
> Tous les chiffres ci-dessous sont **mesurés** sur les vidéos de test, sauf mention « estimé ».

---

## Pipeline

```
vidéo
  │  1. Détection        YOLO26n (pré-entraîné COCO) : boîtes « person » et « sports ball »
  │  2. Tracking         ByteTrack : un ID par joueur d'une image à l'autre
  │  3. Recollage        IDs coupés par une occlusion recollés (temps, distance, couleur du maillot)
  │  4. Équipes          K-means sur la couleur du maillot (teinte + vivacité)
  │  5. Terrain          masque de pelouse (couleur mesurée par vidéo) → spectateurs exclus
  │  6. Calibration      homographie image → terrain à partir de repères réglementaires cliqués
  │  7. Caméra mobile    flux optique (Lucas-Kanade) + RANSAC : homographie propagée à chaque image
  │  8. Mètres           pieds de chaque joueur → position (x, y) en mètres ; objets immobiles retirés
  │  9. Lissage          médiane + moyenne glissantes (le tremblement gonflerait les distances)
  │ 10. Statistiques     distance, vitesses, zones d'intensité, sprints, possession, passes, heatmaps
  ▼
CSV + vidéos de contrôle + graphiques
```

**Où est l'IA ?** Le deep learning sert à la **détection** (YOLO). Le reste est de la vision par
ordinateur classique et des mathématiques (filtre de Kalman, homographie, flux optique, K-means
non supervisé), ce qui rend chaque résultat **explicable** (ex. : une vitesse retirée parce
qu'elle dépassait la limite plausible fixée pour la vidéo).

---

## Résultats mesurés

### Clip 1 : entraînement filmé par drone (491 images, 24 fps)

| Étape | Résultat |
|---|---|
| Détection (CPU, imgsz 1280) | 3,7 images/s |
| Tracking ByteTrack | 74 IDs bruts ; BoT-SORT testé : pas de gain (39 vs 37 IDs ≥ 1 s), plus lent |
| Recollage des IDs | 10 paires recollées, **vérifiées à l'œil : 10/10** ; 37 → 32 personnes suivies ≥ 1 s |
| Équipes (K-means, K = 4) | **33/35 IDs** bien classés (la version couleur Lab échouait : bleu pâle ≈ blanc) |
| Filtre terrain | 15 spectateurs derrière le grillage exclus |

### Clip 2 : entraînement en salle, drone mobile (450 images, 29,97 fps)

| Étape | Résultat |
|---|---|
| Calibration manuelle (repères de la surface de réparation) | erreur moyenne **0,17 à 0,32 m** |
| Propagation de l'homographie (flux optique) | 449/449 mouvements estimés, médiane 370 points fiables |
| **Dérive** après 150 images (5 s), vérifiée par une 2ᵉ calibration manuelle | **0,46 m** |
| Objets immobiles | plot orange détecté comme « personne » retiré ; personnes arrêtées gardées |
| Lissage | enfant immobile : 14,7 m « parcourus » en brut → 2,9 m après lissage |
| Intensité par équipe | jaunes 106 m/min, rouges 100 m/min |
| Vitesses | pics irréalistes (> 25 km/h, limite fixée pour des enfants) retirés ; 1 piste suspecte écartée |

![Heatmaps par équipe](docs/images/heatmap_equipes.jpg)

---

## Limites connues (honnêteté)

- **Pistes ≠ joueurs** : un même enfant peut avoir plusieurs pistes si son ID n'a pas pu être recollé.
  Les statistiques sont données **par piste**.
- **YOLO pré-entraîné (COCO)** : confond parfois un plot avec une personne, détecte mal un petit
  ballon, ne distingue pas joueur / gardien / arbitre. → réentraînement prévu (Phase 8).
- **Possession** : la logique est testée sur données contrôlées, mais **non exploitable sur le clip 2**
  (exercice à plusieurs ballons : 156 images sur 297 contiennent plusieurs « ballons »).
  Elle suppose un match à un seul ballon.
- **Ballon en l'air** : l'homographie ne vaut que pour le sol ; un ballon en l'air est mal placé.
- **Heatmaps** : elles montrent ce que la caméra a filmé, pas tout le terrain.
- **Calibration manuelle** : il faut cliquer des repères sur une image par vidéo (et par plan).
- **Retransmissions TV** (changements de plan, ralentis) : pas encore gérées (Phase 8).

---

## Installation

Python 3.11, Windows (Git Bash) ou Linux.

```bash
git clone https://github.com/Atou-D10/football-analysis.git
cd football-analysis
python -m venv venv
source venv/Scripts/activate      # Linux/Mac : source venv/bin/activate
python -m pip install -r requirements.txt
```

Le modèle `yolo26n.pt` est téléchargé automatiquement par Ultralytics au premier lancement
(à placer dans `models/`).

## Utilisation (dans l'ordre)

Les vidéos vont dans `data/videos/`, les sorties sont écrites dans `data/outputs/`,
la configuration de chaque vidéo dans `configs/<video>.yaml`.

```bash
V=video2_clip.mp4
python src/check_video.py $V                 # infos de la vidéo
python src/track_video.py $V                 # détection + tracking -> CSV des boîtes
python src/stitch_tracks.py $V               # recollage des IDs coupés
python src/assign_teams.py $V 4              # équipes (K = 4 groupes), mosaïques à vérifier
python src/filter_pitch.py $V                # personnes sur le terrain
python src/planche.py $V                     # planche-contact pour choisir l'image à calibrer
python src/calibrate.py $V 270 surface_11    # clic des repères sur l'image 270
python src/propagate_homography.py $V 270    # homographie à chaque image
python src/check_drift.py $V 420             # (optionnel) dérive, avec une 2e calibration
python src/pitch_view.py $V                  # positions en mètres + vue de dessus
python src/smooth_positions.py $V            # équipes (section « equipes » de la config) + lissage
python src/player_stats.py $V                # distances, vitesses, sprints
python src/possession.py $V                  # possession et passes
python src/heatmaps.py $V                    # heatmaps
```

Exemple de `configs/video2_clip.yaml` (créé par `calibrate.py`, complété à la main) :

```yaml
terrain:
  modele: surface_11          # repères réglementaires IFAB autour d'un but
  # ... dimensions réglementaires
equipes:                      # groupes de la Phase 4 -> équipes
  jaunes: [0]
  rouges: [1, 3]
  ignorer: [2]                # entraîneurs : exclus des statistiques
joueurs:
  vitesse_max_kmh: 25         # au-delà : erreur de suivi (enfants ~25, pros ~36)
```

---

## Structure

```
src/        scripts du pipeline (un par étape)
configs/    configuration et calibrations par vidéo
data/       vidéos (non versionnées) et sorties
docs/       images du README
models/     poids YOLO (non versionnés)
```

## Feuille de route

- [x] Phase 1-6 : détection, tracking, équipes, terrain, statistiques
- [ ] Phase 7 : application web (FastAPI + React), calibration par clic dans la page
- [ ] Phase 8 : notebook Colab public (« Open in Colab »), YOLO réentraîné sur le football,
      match TV de 45 min (détection des changements de plan, calibration automatique)

## Crédits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), ByteTrack, OpenCV, scikit-learn.
- Vidéos de test : non incluses dans le dépôt. Source du clip 2 : *(à compléter)*.
