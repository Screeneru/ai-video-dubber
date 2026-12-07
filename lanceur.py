"""Lanceur du doublage : installe l'environnement puis enchaîne les étapes, avec un journal.

  python lanceur.py preparer   installe PyTorch (CPU), XTTS, Whisper, Demucs, ffmpeg
                               puis sépare la voix et transcrit la vidéo
  python lanceur.py doubler    génère la voix anglaise clonée et remonte la vidéo
  python lanceur.py tout       preparer puis doubler d'un coup (traduction automatique) ;
                               avec ATTENTE_RELECTURE=30, attend jusqu'à 30 min une traduction
                               relue (travail/en_relu.srt + travail/go.txt) avant de doubler

La vidéo traitée est la plus récemment déposée dans ce dossier (mp4, mkv, mov, webm…),
hors résultats *_EN. Le doublage sort à côté sous le nom <nom de la vidéo>_EN.mp4.
Facultatif : un fichier indice.txt contenant des noms propres aide la transcription.

Tout ce qui s'affiche est aussi écrit dans journal.txt. Les fichiers etape_ok.txt et
erreur.txt indiquent comment la dernière étape s'est terminée.
"""
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "journal.txt"
PY = Path(sys.executable)            # python de l'environnement env\ créé par le .bat
TRAVAIL = "travail"
VIDEOS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


def video_source():
    """La vidéo déposée le plus récemment dans le dossier (hors résultats *_EN)."""
    cands = [p for p in HERE.iterdir()     # on ignore nos résultats : *_EN et *_EN_sans_timbre
             if p.is_file() and p.suffix.lower() in VIDEOS and not re.search(r"_EN($|_)", p.stem)]
    if not cands:
        raise RuntimeError(f"aucune vidéo dans {HERE} : dépose ta vidéo (mp4, mkv…) dans ce dossier")
    # sous Windows, st_ctime = date d'arrivée dans le dossier (une copie garde l'ancienne mtime)
    return max(cands, key=lambda p: max(p.stat().st_mtime, p.stat().st_ctime))


def indice():
    f = HERE / "indice.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class CommandFailed(RuntimeError):
    def __init__(self, msg, output):
        super().__init__(msg)
        self.output = output


def run(cmd, env=None):
    cmd = [str(c) for c in cmd]
    say("$ " + " ".join(cmd))
    e = os.environ.copy()
    e.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
              "PYTHONFAULTHANDLER": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})
    e.update(env or {})
    p = subprocess.Popen(cmd, cwd=HERE, env=e, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = bytearray()
    with open(LOG, "ab") as f:            # affiche ET journalise au fil de l'eau
        while True:
            chunk = p.stdout.read1(65536)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            f.write(chunk)
            f.flush()
            out += chunk
    rc = p.wait()
    if rc != 0:
        raise CommandFailed(f"la commande a échoué (code {rc}) : {' '.join(cmd)[:200]}",
                            out.decode("utf-8", "replace"))


def uv():
    exe = shutil.which("uv")
    if not exe:
        raise RuntimeError("uv introuvable dans le PATH")
    return exe


def installer():
    say("== Installation : PyTorch (CPU), XTTS-v2, faster-whisper, Demucs, ffmpeg ==")
    common = [uv(), "pip", "install", "--python", PY, "-c", "contraintes.txt", "--torch-backend=cpu"]
    run(common + ["torch", "torchaudio", "soundfile"])
    run(common + ["coqui-tts", "faster-whisper", "openai-whisper", "demucs", "scipy",
                  "imageio-ffmpeg"])


def preparer():
    src = video_source()
    installer()
    say(f"== Séparation voix / musique et transcription de « {src.name} » ==")
    run([PY, "doublage_en.py", "prepare", src.name, "--indice", indice(), "--dossier", TRAVAIL])


# nom du module importé -> nom du paquet à installer, quand ils diffèrent
PAQUETS = {"yaml": "pyyaml", "sklearn": "scikit-learn", "cv2": "opencv-python-headless",
           "PIL": "pillow", "skimage": "scikit-image", "dateutil": "python-dateutil",
           "google": "protobuf", "jamo": "jamo", "Levenshtein": "levenshtein"}


# XTTS casse avec les transformers récents (>= 5.1) : versions connues pour fonctionner
VERSIONS_TRANSFORMERS = ["5.0.0", "4.57.6"]
ERREUR_TRANSFORMERS = re.compile(r"get_seq_length|isin_mps_friendly|"
                                 r"cannot import name '\w+' from 'transformers")


def doubler():
    say("== Voix anglaise clonée et montage ==")
    pip = [uv(), "pip", "install", "--python", PY, "-c", "contraintes.txt", "--torch-backend=cpu"]
    versions = list(VERSIONS_TRANSFORMERS)
    # six : dépendance oubliée par l'installation de XTTS ; transformers : version compatible
    run(pip + ["six", f"transformers=={versions.pop(0)}"])
    for essai in range(8):
        try:
            # Licence non commerciale de XTTS-v2 (CPML) acceptée par l'utilisateur.
            sortie = f"{video_source().stem}_EN.mp4"
            run([PY, "doublage_en.py", "synth", "--dossier", TRAVAIL, "--sortie", sortie],
                env={"COQUI_TOS_AGREED": "1"})
            return
        except CommandFailed as exc:
            if essai == 7:
                raise
            m = re.search(r"Module Python manquant \(([\w.]+)\)", exc.output)
            if m:
                module = m.group(1).split(".")[0]
                paquet = PAQUETS.get(module, module)
                say(f"   Module « {module} » manquant : installation de {paquet}, puis nouvel essai.")
                run(pip + [paquet])
            elif ERREUR_TRANSFORMERS.search(exc.output) and versions:
                v = versions.pop(0)
                say(f"   XTTS incompatible avec cette version de transformers : essai avec {v}.")
                run(pip + [f"transformers=={v}"])
            else:
                raise


def attendre_relecture(minutes):
    """Une traduction relue déposée dans travail/en_relu.srt (puis travail/go.txt) remplace la
    traduction automatique ; sans rien reçu dans le délai, on garde la traduction auto."""
    if minutes <= 0:
        return
    work = HERE / TRAVAIL
    mine, go = work / "en_relu.srt", work / "go.txt"
    say(f"== En attente de la traduction relue ({minutes} min max)… ==")
    fin = time.time() + minutes * 60
    while time.time() < fin:
        if go.exists() and mine.exists():
            if (work / "en.srt").exists():
                shutil.copyfile(work / "en.srt", work / "en_auto.srt")   # traduction auto gardée
            shutil.copyfile(mine, work / "en.srt")
            say("   Traduction relue reçue, on enchaîne.")
            return
        time.sleep(5)
    say("   Rien reçu : on garde la traduction automatique de Whisper.")


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    for marker in ("etape_ok.txt", "erreur.txt"):
        (HERE / marker).unlink(missing_ok=True)
    t0 = time.time()
    say(f"===== Étape « {step} » — Python {platform.python_version()} — {platform.platform()} =====")
    try:
        if step == "preparer":
            preparer()
        elif step == "doubler":
            doubler()
        elif step == "tout":
            for old in ("go.txt", "en_relu.srt"):          # signaux d'un essai précédent
                (HERE / TRAVAIL / old).unlink(missing_ok=True)
            preparer()
            attendre_relecture(int(os.environ.get("ATTENTE_RELECTURE", "0") or 0))
            doubler()
        else:
            raise RuntimeError("usage : lanceur.py preparer|doubler|tout")
        (HERE / "etape_ok.txt").write_text(step, encoding="utf-8")
        say(f"== Étape « {step} » terminée en {(time.time() - t0) / 60:.1f} min ==")
    except Exception as exc:
        (HERE / "erreur.txt").write_text(f"{step}: {exc}", encoding="utf-8")
        say(f"!! ERREUR : {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
