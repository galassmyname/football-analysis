"""Convertit une vidéo produite par OpenCV en vidéo lisible dans un navigateur.

Pourquoi ?
  OpenCV écrit nos vidéos avec le codec « mp4v » (MPEG-4 partie 2). Les navigateurs
  (Chrome, Firefox, Edge) ne savent PAS le lire : la balise <video> reste noire.
  Ils lisent le H.264. On réencode donc avec ffmpeg :
      ffmpeg -i entree.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart sortie_web.mp4
  - libx264 : encodeur H.264
  - yuv420p : format de couleurs compatible avec tous les lecteurs
  - faststart : la vidéo peut commencer à jouer avant d'être entièrement téléchargée

ffmpeg utilisé : celui du système s'il existe, sinon celui fourni par le paquet
  imageio-ffmpeg (python -m pip install imageio-ffmpeg), qui embarque un ffmpeg tout prêt.

Utilisation seule :
    python src/web_video.py data/outputs/video2_clip_bytetrack_vue2d.mp4
"""
import shutil
import subprocess
import sys
from pathlib import Path


def trouver_ffmpeg():
    chemin = shutil.which("ffmpeg")
    if chemin:
        return chemin
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def vers_h264(entree):
    """Crée <nom>_web.mp4 à côté de la vidéo. Renvoie son chemin, ou None si ffmpeg est introuvable."""
    entree = Path(entree)
    sortie = entree.with_name(f"{entree.stem}_web.mp4")
    ffmpeg = trouver_ffmpeg()
    if ffmpeg is None:
        print("(ffmpeg introuvable : vidéo web non créée. Installe-le : python -m pip install imageio-ffmpeg)")
        return None
    commande = [ffmpeg, "-y", "-loglevel", "error", "-i", str(entree), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "26", str(sortie)]
    res = subprocess.run(commande, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"(Échec de la conversion web : {res.stderr.strip()[:300]})")
        return None
    return sortie


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Utilisation : python src/web_video.py <video.mp4>")
    resultat = vers_h264(sys.argv[1])
    print(f"Vidéo web : {resultat}" if resultat else "Conversion impossible.")
