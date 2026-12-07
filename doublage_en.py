#!/usr/bin/env python3
"""
doublage_en.py - Double une video francaise en anglais en gardant la voix d'origine (clonee).

Chaine 100 % locale et gratuite :
  1. yt-dlp          recupere la video (ou prend un fichier local)
  2. Demucs          separe la voix de la musique et des bruitages
  3. faster-whisper  transcrit en francais (fr.srt) et pre-traduit en anglais (en.srt)
  4. XTTS-v2         dit le texte anglais avec la voix clonee du locuteur
  5. ffmpeg + numpy  cale chaque replique sur le timing d'origine, remixe avec la musique
                     et remonte la video (piste anglaise par defaut + piste francaise d'origine
                     + sous-titres anglais)

Utilisation :
  python doublage_en.py prepare "https://www.youtube.com/watch?v=..."   (ou un fichier video)
      -> relire / corriger doublage/en.srt (texte anglais + timing)
  python doublage_en.py synth
  ou tout d'un coup :
  python doublage_en.py all "https://www.youtube.com/watch?v=..."

Le dossier de travail (./doublage par defaut) garde tout : on peut corriger en.srt et relancer
'synth' autant de fois que voulu, seules les repliques modifiees sont regenerees.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, firwin2, welch

SR = 44100          # frequence de travail du mixage
TTS_SR = 24000      # frequence de sortie de XTTS-v2
WHISPER_SR = 16000
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
LABEL = "Doublage anglais non officiel généré par IA (voix clonée)"
FFMPEG = "ffmpeg"   # remplacé au démarrage par le ffmpeg trouvé (système ou imageio-ffmpeg)
MIN_TEMPO = 0.92    # une réplique trop courte est un peu ralentie (au plus -8 %) pour coller aux lèvres


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # Windows sans ffmpeg installé : binaire fourni par le paquet Python imageio-ffmpeg
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# --------------------------------------------------------------------------- outils
def log(msg):
    print(f"\n▶ {msg}", flush=True)


def warn(msg):
    print(f"  ⚠ {msg}", flush=True)


def run(cmd, env=None, quiet=False):
    cmd = [str(c) for c in cmd]
    print("  $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env, stderr=subprocess.PIPE if quiet else None)


def decode(path, sr, channels):
    """Decode n'importe quel fichier audio/video en float32, forme (N, channels)."""
    out = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-f", "f32le",
         "-ac", str(channels), "-ar", str(sr), "pipe:1"],
        check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).reshape(-1, channels).copy()


def ffmpeg_af(x, sr_in, af, sr_out):
    """Passe un signal mono float32 dans un filtre ffmpeg (-af) puis le reechantillonne."""
    out = subprocess.run(
        [FFMPEG, "-v", "error", "-f", "f32le", "-ar", str(sr_in), "-ac", "1", "-i", "pipe:0",
         "-af", af, "-f", "f32le", "-ar", str(sr_out), "-ac", "1", "pipe:1"],
        input=np.ascontiguousarray(x, dtype=np.float32).tobytes(),
        check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def save_wav(path, x, sr):
    x = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    wavfile.write(str(path), sr, (x * 32767).astype(np.int16))


def frame_rms(x, sr, win):
    n = max(1, int(win * sr))
    k = len(x) // n
    if k == 0:
        return np.zeros(0, dtype=np.float32), n
    return np.sqrt(np.mean(x[: k * n].reshape(k, n) ** 2, axis=1) + 1e-12), n


def trim_silence(x, sr, thresh_db=-40.0, pad=0.04):
    rms, n = frame_rms(x, sr, 0.01)
    if len(rms) == 0:
        return x
    idx = np.where(rms > rms.max() * 10 ** (thresh_db / 20))[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] * n - int(pad * sr))
    b = min(len(x), (idx[-1] + 1) * n + int(pad * sr))
    return x[a:b]


def active_rms(x, sr):
    """Niveau moyen sur les passages ou ca parle (ignore les silences)."""
    rms, _ = frame_rms(x, sr, 0.05)
    act = rms[rms > rms.max() * 0.1] if len(rms) else rms
    return float(np.sqrt(np.mean(act ** 2))) if len(act) else 0.0


def fade(x, sr, ms=8):
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


# --------------------------------------------------------------------------- sous-titres
def fmt_ts(t):
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


_TS = re.compile(r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")


def parse_ts(txt):
    m = _TS.search(txt)
    if not m:
        raise ValueError(f"horodatage illisible : {txt!r}")
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


_ALT = re.compile(r"\{([^{}|]*)\|([^{}]*)\}")
_TAG = re.compile(r"^\s*\[([^\[\]]{1,20})\]\s*")


def speaker_of(text):
    """[A] / [B]… en début de réplique = quelle voix la dit (None si pas d'étiquette)."""
    m = _TAG.match(text)
    return m.group(1).strip() if m else None


def untag(text):
    return _TAG.sub("", text, count=1)


def spoken(text):
    """{affiché|prononcé} -> ce que la voix dit (ex. {Guillaume|Ghee-yohm} -> Ghee-yohm)."""
    return _ALT.sub(lambda m: m.group(2), untag(text))


def shown(text):
    """{affiché|prononcé} -> ce que les sous-titres affichent (ex. -> Guillaume)."""
    return _ALT.sub(lambda m: m.group(1), untag(text))


def write_srt(path, segs):
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(segs, 1):
            f.write(f"{i}\n{fmt_ts(s['start'])} --> {fmt_ts(s['end'])}\n{s['text'].strip()}\n\n")


def read_srt(path):
    txt = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    segs = []
    for block in re.split(r"\n\s*\n", txt.strip()):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        k = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if k is None:
            continue
        a, b = lines[k].split("-->", 1)
        text = " ".join(lines[k + 1:]).strip()
        if text:
            segs.append({"start": parse_ts(a), "end": parse_ts(b), "text": text})
    segs.sort(key=lambda s: s["start"])
    return segs


# --------------------------------------------------------------------------- etape 1 : video
def find_source(work):
    cands = [p for p in work.glob("source.*")
             if p.is_file() and p.name.count(".") == 1 and p.suffix not in (".part", ".ytdl")]
    if not cands:
        sys.exit("✖ Aucune vidéo source dans le dossier de travail : lance d'abord « prepare ».")
    return max(cands, key=lambda p: p.stat().st_mtime)


def fetch_video(src, work):
    if re.match(r"^https?://", src, re.I):
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            sys.exit('✖ yt-dlp manquant : uv pip install "yt-dlp[default]" deno')
        env = os.environ.copy()   # deno (installé dans le venv ou ~/.deno/bin) doit être dans le PATH
        extra = [str(Path(sys.executable).parent), str(Path.home() / ".deno" / "bin")]
        env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
        log("Téléchargement de la vidéo (yt-dlp)…")
        run([sys.executable, "-m", "yt_dlp", "--no-playlist", "--force-overwrites",
             "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
             "--merge-output-format", "mp4",
             "-o", str(work / "source.%(ext)s"), src], env=env)
    else:
        p = Path(src).expanduser().resolve()
        if not p.is_file():
            sys.exit(f"✖ Fichier introuvable : {p}")
        dest = work / ("source" + (p.suffix.lower() or ".mp4"))
        if p != dest.resolve():
            shutil.copyfile(p, dest)   # copie (l'original n'est jamais modifié)
    return find_source(work)


# --------------------------------------------------------------------------- etape 2 : separation
def separate(work, src):
    log("Séparation voix / musique (Demucs htdemucs)…")
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    # Modèles officiels Meta vérifiés par hash : on garde le chargement complet d'origine,
    # que les versions récentes de PyTorch ont rendu strict par défaut.
    hub_load = torch.hub.load_state_dict_from_url

    def hub_compat(*a, **k):
        k.setdefault("weights_only", False)
        return hub_load(*a, **k)

    torch.hub.load_state_dict_from_url = hub_compat
    model = get_model("htdemucs")
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    mix = decode(src, model.samplerate, model.audio_channels)          # (N, 2)
    wav = torch.from_numpy(mix.T.copy())
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(model, ((wav - mean) / std)[None], device=dev,
                              shifts=1, split=True, overlap=0.25, progress=True)[0]
    sources = (sources * std + mean).cpu().numpy()                     # (4, 2, N)
    vocals = sources[list(model.sources).index("vocals")]
    bed = sources.sum(axis=0) - vocals
    save_wav(work / "voix_fr.wav", vocals.T, model.samplerate)
    save_wav(work / "musique.wav", bed.T, model.samplerate)
    print("  -> voix_fr.wav (voix seule) et musique.wav (tout sauf la voix)")


# --------------------------------------------------------------------------- etape 3 : texte
def transcribe(work, model_size, hint, compute="int8", engine="faster-whisper"):
    audio = decode(work / "voix_fr.wav", WHISPER_SR, 1)[:, 0]
    if engine == "transformers":
        # Moteur de secours : Whisper via PyTorch/transformers (sans CTranslate2).
        log(f"Transcription (fr) + pré-traduction (en) avec transformers « whisper-{model_size} »…")
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model=f"openai/whisper-{model_size}",
                       device="cpu")
        dur = len(audio) / WHISPER_SR

        def segments(task, prompt=None):
            out = asr({"raw": audio.copy(), "sampling_rate": WHISPER_SR}, return_timestamps=True,
                      generate_kwargs={"language": "french", "task": task})
            segs = []
            for c in out.get("chunks") or [{"timestamp": (0.0, dur), "text": out.get("text", "")}]:
                a, b = c.get("timestamp") or (0.0, dur)
                if c.get("text", "").strip():
                    segs.append({"start": float(a or 0.0), "end": float(b if b is not None else dur),
                                 "text": c["text"].strip()})
            return segs
    elif engine == "openai-whisper":
        # Whisper d'origine (OpenAI, PyTorch) : indépendant de CTranslate2 et de transformers.
        log(f"Transcription (fr) + pré-traduction (en) avec openai-whisper « {model_size} »…")
        import whisper
        model = whisper.load_model(model_size, device="cpu")

        def segments(task, prompt=None):
            r = model.transcribe(audio, language="fr", task=task, fp16=False, verbose=False,
                                 condition_on_previous_text=False, initial_prompt=prompt)
            return [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip()}
                    for s in r["segments"] if s["text"].strip()]
    else:
        log(f"Transcription (fr) + pré-traduction (en) avec faster-whisper « {model_size} » ({compute})…")
        from faster_whisper import WhisperModel
        model = WhisperModel(model_size, device="cpu", compute_type=compute)

        def segments(task, prompt=None):
            it, _ = model.transcribe(audio, language="fr", task=task, beam_size=5, vad_filter=True,
                                     condition_on_previous_text=False, initial_prompt=prompt)
            return [{"start": s.start, "end": s.end, "text": s.text.strip()}
                    for s in it if s.text.strip()]

    fr = segments("transcribe", hint or None)
    if not fr:
        sys.exit("✖ Aucune parole détectée dans voix_fr.wav.")
    en = segments("translate")
    write_srt(work / "fr.srt", fr)
    en_path = work / "en.srt"
    if en_path.exists():
        shutil.copyfile(en_path, work / "en.srt.bak")
        warn("Ton ancien en.srt a été sauvegardé dans en.srt.bak")
    write_srt(en_path, en)
    print("\n  — Français (fr.srt) —")
    for s in fr:
        print(f"  {fmt_ts(s['start'])}  {s['text']}")
    print("\n  — Anglais, traduction automatique (en.srt) —")
    for s in en:
        print(f"  {fmt_ts(s['start'])}  {s['text']}")


# --------------------------------------------------------------------------- etape 4 : voix
def build_reference(work, start=None, end=None, max_len=30.0):
    """ref.wav = échantillon de la voix d'origine pour le clonage (que des passages parlés)."""
    voc = decode(work / "voix_fr.wav", TTS_SR, 1)[:, 0]
    if start is not None or end is not None:
        a = int((start or 0.0) * TTS_SR)
        b = int(end * TTS_SR) if end is not None else len(voc)
        ref = voc[a:b]
    else:
        parts, total = [], 0.0
        gap = np.zeros(int(0.15 * TTS_SR), dtype=np.float32)
        fr = read_srt(work / "fr.srt") if (work / "fr.srt").exists() else []
        for s in fr:
            a = int(max(s["start"] - 0.05, 0.0) * TTS_SR)
            b = int((s["end"] + 0.10) * TTS_SR)
            if b > a:
                parts += [voc[a:b], gap]
                total += (b - a) / TTS_SR
            if total >= max_len:
                break
        ref = np.concatenate(parts) if parts else voc
    ref = ref[: int(max_len * TTS_SR)]
    if len(ref) < TTS_SR * 3:
        sys.exit("✖ Échantillon de voix trop court (< 3 s) : vérifie --ref-debut / --ref-fin.")
    peak = float(np.abs(ref).max()) or 1.0
    save_wav(work / "ref.wav", ref / peak * 0.9, TTS_SR)
    print(f"  -> ref.wav : {len(ref) / TTS_SR:.1f} s de voix d'origine pour le clonage")
    return work / "ref.wav"


def build_references(work, segs, start=None, end=None):
    """Une référence par voix étiquetée ([A], [B]…) dans en.srt, prise sur ses propres
    répliques ; les répliques sans étiquette gardent la référence commune (ref.wav)."""
    common = build_reference(work, start, end)
    speakers = sorted({speaker_of(s["text"]) for s in segs} - {None})
    refs = {}
    if speakers:
        voc = decode(work / "voix_fr.wav", TTS_SR, 1)[:, 0]
        gap = np.zeros(int(0.15 * TTS_SR), dtype=np.float32)
        for spk in speakers:
            parts = []
            for s in segs:
                if speaker_of(s["text"]) == spk:
                    a = int(max(s["start"] - 0.05, 0.0) * TTS_SR)
                    b = int((s["end"] + 0.10) * TTS_SR)
                    parts += [voc[a:b], gap]
            x = np.concatenate(parts)[: int(30 * TTS_SR)] if parts else np.zeros(0, np.float32)
            dur = len(x) / TTS_SR
            if dur < 0.8 or not np.abs(x).max() > 0:
                warn(f"Voix [{spk}] : {dur:.1f} s d'audio, trop peu : elle prend la voix commune.")
                continue
            if dur < 3:
                warn(f"Voix [{spk}] : seulement {dur:.1f} s pour la cloner, ressemblance plus faible.")
            p = work / f"ref_{re.sub(r'[^0-9A-Za-z]', '_', spk)}.wav"
            save_wav(p, x / float(np.abs(x).max()) * 0.9, TTS_SR)
            print(f"  -> {p.name} : {dur:.1f} s de la voix [{spk}]")
            refs[spk] = p
    return lambda s: refs.get(speaker_of(s["text"]), common)


def load_xtts():
    import torch
    from TTS.api import TTS

    try:  # secours : si torchaudio/torchcodec n'arrive pas à lire ref.wav, on passe par ffmpeg
        import TTS.tts.models.xtts as xm
        if hasattr(xm, "load_audio"):
            orig = xm.load_audio

            def safe_load(path, sampling_rate, *a, **k):
                try:
                    return orig(path, sampling_rate, *a, **k)
                except Exception:
                    x = decode(path, sampling_rate, 1)[:, 0]
                    return torch.from_numpy(np.clip(x, -1.0, 1.0)).unsqueeze(0)

            xm.load_audio = safe_load
    except Exception:
        pass
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  (calcul sur {dev.upper()})")
    return TTS(XTTS_MODEL).to(dev)


_TTS = None


def get_tts():
    global _TTS
    if _TTS is None:
        log("Chargement de XTTS-v2 (1er lancement : ~1,8 Go à télécharger, "
            "et il faut accepter sa licence non commerciale en tapant « y »)…")
        _TTS = load_xtts()
    return _TTS


def say_en(text, ref):
    """Une prise de XTTS (anglais, voix clonée), en float32 à TTS_SR."""
    tts = get_tts()
    wav = tts.tts(text=text, speaker_wav=str(ref), language="en")
    sr = getattr(getattr(tts, "synthesizer", None), "output_sample_rate", TTS_SR) or TTS_SR
    clip = np.asarray(wav, dtype=np.float32).reshape(-1)
    return ffmpeg_af(clip, sr, "anull", TTS_SR) if sr != TTS_SR else clip


def clip_file(work, ref, text):
    ref_id = hashlib.sha1(ref.read_bytes()).hexdigest()[:12]
    key = hashlib.sha1(f"{ref_id}|en|{text}".encode("utf-8")).hexdigest()[:16]
    return work / "tts" / f"{key}.wav"


_REF_EMB, _SIM_OK = {}, True


def similarity(clip, ref, work):
    """Ressemblance d'une prise avec la voix d'origine : cosinus entre les empreintes vocales
    calculées par l'encodeur de locuteur de XTTS (1 = identique). None si indisponible."""
    global _SIM_OK
    if not _SIM_OK:
        return None
    try:
        import torch
        model = get_tts().synthesizer.tts_model
        if str(ref) not in _REF_EMB:
            _, e = model.get_conditioning_latents(audio_path=[str(ref)])
            _REF_EMB[str(ref)] = e.detach().flatten().float().cpu()
        tmp = work / "tts" / "_prise.wav"
        save_wav(tmp, clip, TTS_SR)
        _, e = model.get_conditioning_latents(audio_path=[str(tmp)])
        e = e.detach().flatten().float().cpu()
        return float(torch.nn.functional.cosine_similarity(e, _REF_EMB[str(ref)], dim=0))
    except Exception as exc:
        _SIM_OK = False
        warn(f"Mesure de ressemblance indisponible ({type(exc).__name__}) : choix à la durée.")
        return None


def takes_done(choice):
    """Nombre de prises déjà comparées pour une réplique (fichier .choix « 2 / 3 »), 0 si aucune.
    Si on demande plus de prises qu'avant, la meilleure déjà gardée repart en concurrence."""
    if not choice.exists():
        return 0
    m = re.search(r"/\s*(\d+)", choice.read_text(encoding="utf-8", errors="replace"))
    return int(m.group(1)) if m else 10 ** 6


def synthesize(work, segs, ref_for, redo, n_takes=6, max_tempo=1.3):
    """Pour chaque réplique : n prises XTTS, on garde celle qui ressemble le plus à la voix
    d'origine parmi celles qui tiennent dans la durée de la réplique d'origine."""
    (work / "tts").mkdir(exist_ok=True)
    clips, made = [], 0
    for i, s in enumerate(segs, 1):
        text, ref = spoken(s["text"]), ref_for(s)
        f = clip_file(work, ref, text)
        choice = f.with_suffix(".choix")
        force = i in redo or "all" in redo
        if f.exists() and not force and (n_takes <= 1 or takes_done(choice) >= n_takes):
            clips.append(decode(f, TTS_SR, 1)[:, 0])
            continue
        if made == 0:
            get_tts()
            log(f"Synthèse avec la voix clonée ({n_takes} prise(s) par réplique, "
                f"on garde la plus ressemblante)…")
        spk = speaker_of(s["text"])
        print(f"  [{i}] {f'({spk}) ' if spk else ''}{text}", flush=True)
        takes = [decode(f, TTS_SR, 1)[:, 0]] if f.exists() and not force else []
        own = max(0.3, s["end"] - s["start"])
        expected = len(text) / 15.0
        for rnd in range(2):                     # 2e tour seulement si aucune prise ne tient
            while len(takes) < n_takes * (rnd + 1):
                takes.append(say_en(text, ref))
            lens = [len(tidy(t)) / TTS_SR for t in takes]
            valid = [k for k, d in enumerate(lens) if d >= 0.55 * expected] or list(range(len(takes)))
            fit = [k for k in valid if lens[k] <= own * max_tempo]
            if fit or n_takes <= 1:
                break
        sims = [similarity(t, ref, work) for t in takes] if len(takes) > 1 else [None]
        pool = fit or valid
        if None not in sims and len(pool) > 1:
            best = max(pool, key=lambda k: (round(sims[k], 3), -lens[k]))   # égalité : la plus courte
        else:
            best = pool[0] if fit else min(pool, key=lambda k: lens[k])
        if len(takes) > 1:
            desc = ", ".join(f"{lens[k]:.1f}s" + (f"/{sims[k]:.3f}" if sims[k] is not None else "")
                             for k in range(len(takes)))
            print(f"      prises (durée/ressemblance) : {desc} -> n°{best + 1}")
        save_wav(f, takes[best], TTS_SR)
        choice.write_text(f"{best + 1} / {len(takes)}", encoding="utf-8")
        clips.append(takes[best])
        made += 1
    print(f"  -> {made} réplique(s) générée(s), {len(segs) - made} reprise(s) du cache")
    return clips


# --------------------------------------------------------------------------- etape 4b : timbre
_VC, _VC_OK = None, True
VC_MODEL = "voice_conversion_models/multilingual/multi-dataset/openvoice_v2"


def tone_convert(clip, ref, work):
    """Conversion de timbre OpenVoice v2 : rapproche le grain de la voix XTTS de l'original."""
    global _VC, _VC_OK
    if not _VC_OK or len(clip) == 0:
        return clip
    key = hashlib.sha1(clip.tobytes() + ref.read_bytes()).hexdigest()[:16]
    cache = work / "tts" / f"{key}_ov.wav"
    if cache.exists():
        return decode(cache, TTS_SR, 1)[:, 0]
    try:
        if _VC is None:
            log("Chargement d'OpenVoice v2 (conversion de timbre, ~150 Mo la 1re fois)…")
            import torch
            from TTS.api import TTS
            _VC = TTS(VC_MODEL).to("cuda" if torch.cuda.is_available() else "cpu")
        src, dst = work / "tts" / "_vc_src.wav", work / "tts" / "_vc_out.wav"
        save_wav(src, clip, TTS_SR)
        _VC.voice_conversion_to_file(source_wav=str(src), target_wav=str(ref), file_path=str(dst))
        y = decode(dst, TTS_SR, 1)[:, 0]
        if abs(len(y) - len(clip)) > 0.15 * len(clip) or not np.isfinite(y).all():
            warn("Conversion de timbre douteuse sur une réplique : voix XTTS gardée.")
            return clip
        lc, ly = active_rms(clip, TTS_SR), active_rms(y, TTS_SR)
        if lc > 0 and ly > 0:
            y = y * float(np.clip(lc / ly, 0.25, 4.0))      # même niveau qu'avant conversion
        save_wav(cache, y, TTS_SR)
        return y
    except Exception as exc:
        _VC_OK = False
        warn(f"Conversion de timbre OpenVoice indisponible ({type(exc).__name__}: {exc}) : "
             f"voix XTTS gardée.")
        return clip


def eq_match(orig, synth, sr, max_db=9.0):
    """Filtre (FIR, phase linéaire) qui donne à « synth » la couleur spectrale moyenne de « orig »."""
    nper = 2048
    if len(orig) < nper or len(synth) < nper:
        return None
    f, po = welch(orig, sr, nperseg=nper)
    _, ps = welch(synth, sr, nperseg=nper)
    g = 10 * np.log10((po + 1e-14) / (ps + 1e-14))
    band = (f >= 300) & (f <= 3000)
    g -= g[band].mean()                                   # on ne touche pas au volume global
    sm = np.array([g[(f >= fc / 2 ** (1 / 6)) & (f <= fc * 2 ** (1 / 6))].mean() if fc > 0 else g[0]
                   for fc in f])                          # lissage au tiers d'octave
    sm = np.clip(sm, -max_db, max_db)
    sm[f < 80] = 0.0
    hi = f > 9000                                         # au-delà de 9 kHz : retour doux à 0 dB
    sm[hi] *= np.clip(1 - (f[hi] - 9000) / 2000, 0, 1)
    return firwin2(1025, f / (sr / 2), 10 ** (sm / 20))


def f0_track(x, sr, fmin=70.0, fmax=400.0, thr=0.3, gate_db=-30.0):
    """Hauteur de la voix (Hz) toutes les 10 ms, méthode YIN ; 0 = silence ou non voisé."""
    from scipy.signal import resample_poly
    s = WHISPER_SR
    g = np.gcd(int(sr), s)
    y = resample_poly(np.asarray(x, np.float64), s // g, int(sr) // g) if sr != s else np.asarray(x, np.float64)
    hop, win = s // 100, int(0.04 * s)
    tmin, tmax = int(s / fmax), int(s / fmin)
    n = (len(y) - win - tmax) // hop
    if n <= 0:
        return np.zeros(0)
    fr = y[np.arange(n)[:, None] * hop + np.arange(win + tmax)[None, :]]
    nfft = 1 << int(np.ceil(np.log2(2 * win + tmax)))
    r = np.fft.irfft(np.conj(np.fft.rfft(fr[:, :win], nfft)) * np.fft.rfft(fr, nfft), nfft)[:, :tmax + 1]
    sq = np.concatenate([np.zeros((n, 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
    e = sq[:, win:win + tmax + 1] - sq[:, :tmax + 1]          # énergie de la fenêtre décalée de t
    d = np.maximum(e[:, :1] + e - 2 * r, 0.0)                  # fonction de différence
    cm = np.ones_like(d)
    cm[:, 1:] = d[:, 1:] * np.arange(1, tmax + 1) / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
    rms = np.sqrt(e[:, 0] / win + 1e-12)
    loud = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12)) >= gate_db
    f0 = np.zeros(n)
    for i in np.where(loud)[0]:
        cand = np.where(cm[i, tmin:tmax] < thr)[0]
        if len(cand):
            t = cand[0] + tmin
            while t + 1 < tmax and cm[i, t + 1] < cm[i, t]:
                t += 1
            f0[i] = s / t
    return f0


def f0_median(x, sr):
    f = f0_track(x, sr)
    f = f[f > 0]
    return float(np.median(f)) if len(f) >= 8 else None


_RUBBERBAND = None


def has_rubberband():
    """Le ffmpeg utilisé sait-il changer la hauteur en gardant les formants (filtre rubberband) ?"""
    global _RUBBERBAND
    if _RUBBERBAND is None:
        try:
            out = subprocess.run([FFMPEG, "-hide_banner", "-filters"], capture_output=True,
                                 text=True, errors="replace").stdout
            _RUBBERBAND = bool(re.search(r"\srubberband\s", out))
        except Exception:
            _RUBBERBAND = False
    return _RUBBERBAND


def psola_shift(x, sr, ratio):
    """Change la hauteur sans changer la durée ni les formants (TD-PSOLA). Secours sans rubberband."""
    x = np.asarray(x, np.float32)
    f0 = f0_track(x, sr)
    if not (f0 > 0).any():
        return x
    hop_s = 0.01

    def f0_at(t):
        i = int(round(t / sr / hop_s - 2))           # trame YIN centrée sur t (fenêtre de 40 ms)
        return f0[min(max(i, 0), len(f0) - 1)]

    uv = int(0.01 * sr)                                # pas fixe dans les passages non voisés
    marks, t = [], 0
    while t < len(x):
        f = f0_at(t)
        if f > 0:
            T = int(sr / f)
            lo, hi = t - T // 4, t + T // 4 + 1
            if marks:
                lo = max(lo, marks[-1][0] + T // 2)
            lo, hi = max(lo, 0), min(hi, len(x))
            if hi > lo:
                t = lo + int(np.argmax(x[lo:hi]))
            marks.append((t, T, True))
            t += T
        else:
            marks.append((t, uv, False))
            t += uv
    pos = np.array([m[0] for m in marks] + [len(x)])
    y = np.zeros(len(x) + 2 * sr // 50 + 2, np.float64)
    wsum = np.zeros_like(y)
    off = sr // 50                                      # marge à gauche pour les grains du début
    s = float(pos[0])
    while s < len(x):
        si = int(round(s))
        k = int(np.clip(np.searchsorted(pos[:-1], si), 1, len(marks) - 1))
        k = k - 1 if abs(pos[k - 1] - si) <= abs(pos[k] - si) else k
        tk, T, voiced = marks[k]
        a, b = max(tk - T, 0), min(tk + T, len(x))
        w = np.hanning(2 * T + 2)[1:-1][a - (tk - T): 2 * T - ((tk + T) - b)]
        y[off + si - (tk - a): off + si + (b - tk)] += x[a:b] * w
        wsum[off + si - (tk - a): off + si + (b - tk)] += w
        step = max(1, int(pos[k + 1] - tk))             # écart réel avec la marque suivante
        s += step / ratio if voiced else step
    y = y[off:off + len(x)] / np.maximum(wsum[off:off + len(x)], 0.5)
    return y.astype(np.float32)


def pitch_shift(x, sr, semitones):
    ratio = 2 ** (semitones / 12)
    if has_rubberband():
        y = ffmpeg_af(x, sr, f"rubberband=pitch={ratio:.5f}:formant=preserved:pitchq=quality:"
                             f"transients=smooth", sr)
        if len(y) > 0.9 * len(x):
            return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    return psola_shift(x, sr, ratio)


def match_pitch(work, segs, clips, max_st=5.0):
    """Met chaque réplique anglaise à la même hauteur moyenne que la réplique d'origine
    (calme, grave → grave ; excité, aigu → aigu). Formants conservés : le timbre ne bouge pas."""
    log("Hauteur de voix calée réplique par réplique sur l'original…")
    print(f"  (méthode : {'rubberband' if has_rubberband() else 'PSOLA'})")
    voc = decode(work / "voix_fr.wav", TTS_SR, 2).mean(axis=1)
    out = list(clips)
    for i, (s, c) in enumerate(zip(segs, clips), 1):
        fo = f0_median(voc[int(s["start"] * TTS_SR):int(s["end"] * TTS_SR)], TTS_SR)
        fe = f0_median(c, TTS_SR)
        if not fo or not fe:
            print(f"  [{i}] hauteur non mesurable : inchangée")
            continue
        st = 12 * np.log2(fo / fe)
        applied = round(float(np.clip(st, -max_st, max_st)), 1)
        if abs(applied) >= 0.5:
            y = pitch_shift(c, TTS_SR, applied)
            lc, ly = active_rms(c, TTS_SR), active_rms(y, TTS_SR)
            if lc > 0 and ly > 0:
                y = y * float(np.clip(lc / ly, 0.5, 2.0))     # même volume qu'avant
            out[i - 1] = y.astype(np.float32)
        print(f"  [{i}] original {fo:4.0f} Hz | anglais {fe:4.0f} Hz -> "
              f"{applied:+.1f} demi-ton(s){'' if abs(applied) >= 0.5 else ' (déjà bon)'}")
    return out


def apply_timbre(work, segs, clips, ref_for, mode, pitch=True):
    """mode : 'openvoice' (conversion + égalisation), 'eq' (égalisation seule) ou 'aucun'.
    pitch : cale aussi la hauteur de chaque réplique sur celle de l'original."""
    if mode == "aucun":
        return clips
    out = list(clips)
    if mode == "openvoice":
        log("Conversion de timbre (OpenVoice v2) vers la voix d'origine…")
        out = [tone_convert(c, ref_for(s), work) for s, c in zip(segs, out)]
    if pitch:
        try:
            out = match_pitch(work, segs, out)
        except Exception as exc:
            warn(f"Calage de la hauteur impossible ({type(exc).__name__}: {exc}) : hauteur inchangée.")
    log("Égalisation sur la couleur de la voix d'origine…")
    groups = {}
    for k, s in enumerate(segs):
        groups.setdefault(str(ref_for(s)), []).append(k)
    for ref, idx in groups.items():
        orig = decode(ref, TTS_SR, 1)[:, 0]
        synth = np.concatenate([tidy(out[k]) for k in idx])
        fir = eq_match(orig, synth, TTS_SR)
        if fir is None:
            continue
        for k in idx:
            y = fftconvolve(out[k], fir, mode="same").astype(np.float32)
            peak = float(np.abs(y).max())
            out[k] = y / peak * 0.95 if peak > 0.95 else y
        print(f"  -> {Path(ref).name} : égalisation appliquée à {len(idx)} réplique(s)")
    return out


# --------------------------------------------------------------------------- etape 5 : montage
def compress_pauses(x, sr, max_pause=0.18, thresh_db=-25.0):
    """Raccourcit les pauses internes trop longues (XTTS met ~0,5 s à chaque virgule/phrase).
    Seuil à -25 dB sous la crête : les souffles comptent comme pause, pas comme parole."""
    rms, n = frame_rms(x, sr, 0.01)
    if len(rms) == 0:
        return x
    silent = rms <= rms.max() * 10 ** (thresh_db / 20)
    # un souffle ou un clic isolé (<= 30 ms) au milieu d'une pause ne la coupe pas en deux
    i, k = 0, len(silent)
    while i < k:
        if silent[i]:
            i += 1
            continue
        j = i
        while j < k and not silent[j]:
            j += 1
        if j - i <= 3 and i > 0 and j < k:
            silent[i:j] = True
        i = j
    keep = max(2, int(max_pause / 0.01) // 2)          # trames gardées de chaque côté
    out, i, k = [], 0, len(silent)
    while i < k:
        j = i
        while j < k and silent[j] == silent[i]:
            j += 1
        piece = x[i * n:j * n]
        if silent[i] and i > 0 and j < k and (j - i) > 2 * keep:   # pause interne trop longue
            a, b = x[i * n:(i + keep) * n].copy(), x[(j - keep) * n:j * n].copy()
            m = min(len(a), len(b), int(0.003 * sr))
            ramp = np.linspace(1.0, 0.0, m, dtype=np.float32)
            a[len(a) - m:] *= ramp                      # raccord en fondu, sans clic
            b[:m] *= ramp[::-1]
            out += [a, b]
        else:
            out.append(piece)
        i = j
    out.append(x[k * n:])
    return np.concatenate(out)


def tidy(c):
    """Réplique prête à caler : silences de début/fin coupés, pauses internes raccourcies."""
    return compress_pauses(trim_silence(c, TTS_SR), TTS_SR)


def slot_of(segs, i, total):
    """Temps disponible pour la réplique i (0-based) : jusqu'au début de la suivante."""
    s = segs[i]
    nxt = segs[i + 1]["start"] if i + 1 < len(segs) else total
    return max(s["end"] - s["start"], min(nxt, total) - s["start"] - 0.05, 0.3)


def improve_takes(work, segs, clips, ref_for, total, max_tempo, redo=(), extra=2):
    """Réplique trop longue pour tenir dans la durée d'origine même accélérée :
    on fait d'autres prises et on garde la meilleure."""
    clips = list(clips)
    for i, (s, c) in enumerate(zip(segs, clips)):
        slot = max(0.3, s["end"] - s["start"])         # durée de la réplique d'origine
        if len(tidy(c)) / TTS_SR <= slot * max_tempo:
            continue
        text, ref = spoken(s["text"]), ref_for(s)
        f = clip_file(work, ref, text)
        marker = f.with_suffix(".prises")
        if marker.exists() and (i + 1) not in redo and "all" not in redo:
            continue            # déjà tenté lors d'un passage précédent : on garde la meilleure
        log(f"Réplique {i + 1} trop longue ({len(tidy(c)) / TTS_SR:.1f}s pour {slot:.1f}s) : "
            f"{extra} prise(s) de plus…")
        takes = [c] + [say_en(text, ref) for _ in range(extra)]
        lens = [len(tidy(t)) / TTS_SR for t in takes]
        expected = len(text) / 15.0                    # ~15 caractères/s en anglais
        ok = [k for k, d in enumerate(lens) if d >= 0.55 * expected] or list(range(len(takes)))
        best = min(ok, key=lambda k: lens[k])          # la plus courte qui n'est pas tronquée
        print(f"  prises : {', '.join(f'{d:.1f}s' for d in lens)} -> on garde {lens[best]:.1f}s")
        clips[i] = takes[best]
        save_wav(f, takes[best], TTS_SR)
        marker.write_text(" ".join(f"{d:.2f}" for d in lens), encoding="utf-8")
    return clips


def place(segs, clips, total, max_tempo):
    """Cale chaque réplique sur son timing d'origine (accélère un peu si elle déborde)."""
    log("Calage des répliques sur le timing d'origine…")
    track = np.zeros(int(total * SR) + 1, dtype=np.float32)
    cursor, notes = 0.0, []
    for i, (s, c) in enumerate(zip(segs, clips), 1):
        c = tidy(c)
        dur = len(c) / TTS_SR
        at = max(s["start"], cursor)                  # en retard si la précédente a débordé
        nxt = segs[i]["start"] if i < len(segs) else total
        avail = max(0.3, min(nxt, total) - at - 0.05)  # avant la réplique suivante
        # Synchro des lèvres : viser la fin de la réplique d'origine, pas juste « avant la suivante »
        slot = max(0.3, min(s["end"] - at, avail))
        tempo = min(max(dur / slot, MIN_TEMPO), max_tempo)
        c = fade(ffmpeg_af(c, TTS_SR, f"atempo={tempo:.4f}" if abs(tempo - 1) > 0.005 else "anull",
                           SR), SR)
        a = int(at * SR)
        part = track[a:a + len(c)]
        part += c[:len(part)]
        cursor = at + len(c) / SR + 0.06
        late = at - s["start"]
        over = len(c) / SR - slot
        flag = ""
        if over > 0.25 or late > 0.25:
            flag = "  ⚠ trop long : raccourcis cette réplique dans en.srt"
            notes.append(i)
        if a + len(c) > len(track):
            flag += "  ⚠ coupée par la fin de la vidéo"
        print(f"  [{i}] {fmt_ts(s['start'])}  place {slot:4.1f}s | voix {dur:4.1f}s"
              f" -> x{tempo:.2f}{flag}")
    n = min(len(track), int(0.05 * SR))
    track[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return track, notes


def mix_and_mux(work, src, voice, out):
    log("Mixage avec la musique d'origine…")
    bed = decode(work / "musique.wav", SR, 2)
    # niveau par canal : la voix est au centre, un mixage mono par ffmpeg la gonflerait de 3 dB
    vocals_fr = decode(work / "voix_fr.wav", SR, 2).mean(axis=1)
    n = len(bed)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]
    lv, lr = active_rms(voice, SR), active_rms(vocals_fr, SR)
    if lv > 0 and lr > 0:
        voice = voice * float(np.clip(lr / lv, 0.2, 5.0))   # même niveau que la voix d'origine
    mix = bed + voice[:, None]
    peak = float(np.abs(mix).max())
    if peak > 0.89:                 # -1 dBFS : marge pour l'encodage AAC (évite la saturation)
        mix *= 0.89 / peak
    save_wav(work / "voix_en.wav", voice, SR)
    save_wav(work / "mix_en.wav", mix, SR)

    log("Remontage de la vidéo…")
    subs = work / "en_soustitres.srt"      # sous-titres avec l'orthographe normale des noms
    write_srt(subs, [{**s, "text": shown(s["text"])} for s in read_srt(work / "en.srt")])
    base = [FFMPEG, "-y", "-v", "error",
            "-i", src, "-i", work / "mix_en.wav", "-i", subs,
            "-map", "0:v:0", "-map", "1:a:0", "-map", "0:a:0", "-map", "2:s:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            # noms des pistes : « title » pour le MKV, « handler_name » pour le MP4
            "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=English (AI dub)",
            "-metadata:s:a:0", "handler_name=English (AI dub)",
            "-metadata:s:a:1", "language=fra", "-metadata:s:a:1", "title=Français (original)",
            "-metadata:s:a:1", "handler_name=Français (original)",
            "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=English",
            "-metadata:s:s:0", "handler_name=English",
            "-disposition:a:0", "default", "-disposition:a:1", "0", "-disposition:s:0", "0",
            "-metadata", f"comment={LABEL}"]
    out = Path(out)
    if out.suffix.lower() in (".mp4", ".m4v", ".mov"):
        try:
            run(base + ["-c:s", "mov_text", out], quiet=True)
            return out
        except subprocess.CalledProcessError:
            warn("Le MP4 n'accepte pas ce flux vidéo tel quel : sortie en MKV.")
            out = out.with_suffix(".mkv")
    run(base + ["-c:s", "srt", out])
    return out


# --------------------------------------------------------------------------- commandes
def sub_run(*argv):
    """Lance une étape lourde dans son propre processus Python.

    Sous Windows, PyTorch (Demucs, XTTS) et CTranslate2 (Whisper) embarquent chacun leur
    runtime OpenMP : chargés dans le même processus, ils peuvent planter (0xC0000005).
    """
    env = os.environ.copy()
    env.setdefault("PYTHONFAULTHANDLER", "1")   # trace lisible si ça plante quand même
    env.setdefault("PYTHONUNBUFFERED", "1")
    run([sys.executable, Path(__file__).resolve(), *argv], env=env)


def cmd_separer(args, work):
    separate(work, find_source(work))


def cmd_transcrire(args, work):
    transcribe(work, args.whisper, args.indice, args.calcul, args.moteur)


def cmd_prepare(args, work):
    src = fetch_video(args.source, work)
    print(f"  -> {src.name}")
    sub_run("separer", "--dossier", work)
    # Si Whisper plante (vu sous Windows), on réessaie autrement avant d'abandonner.
    attempts = [("faster-whisper", "int8", args.whisper),
                ("faster-whisper", "float32", args.whisper),
                ("openai-whisper", "float32", args.whisper),
                ("transformers", "float32", "small")]
    for i, (engine, compute, size) in enumerate(attempts):
        try:
            sub_run("transcrire", "--dossier", work, "--whisper", size, "--indice", args.indice,
                    "--calcul", compute, "--moteur", engine)
            break
        except subprocess.CalledProcessError:
            if i == len(attempts) - 1:
                raise
            nxt = attempts[i + 1]
            warn(f"La transcription a échoué ({engine}, {compute}) : nouvel essai avec "
                 f"{nxt[0]} ({nxt[1]}, modèle {nxt[2]})…")
    print(f"""
✔ Préparation terminée. Prochaine étape :
  1. Relis {work / 'en.srt'} : c'est le texte que la voix clonée va dire.
     Corrige la traduction si besoin (garde les horodatages). Pour un nom propre,
     écris {{orthographe|prononciation}}, ex. {{Guillaume|Ghee-yohm}} : la voix dit
     « Ghee-yohm », les sous-titres affichent « Guillaume ».
  2. Lance :  python {Path(sys.argv[0]).name} synth{' --dossier ' + str(args.dossier) if args.dossier != 'doublage' else ''}""")


def cmd_synth(args, work):
    src = find_source(work)
    for need in ("voix_fr.wav", "musique.wav", "en.srt"):
        if not (work / need).exists():
            sys.exit(f"✖ {need} manquant dans {work} : lance d'abord « prepare ».")
    segs = read_srt(work / "en.srt")
    if not segs:
        sys.exit("✖ en.srt est vide.")
    log("Échantillon(s) de voix pour le clonage…")
    ref_for = build_references(work, segs, args.ref_debut, args.ref_fin)
    clips = synthesize(work, segs, ref_for, args.refaire, args.prises, args.tempo_max)
    total = len(decode(work / "musique.wav", SR, 1)) / SR
    final = Path(args.sortie or work / "video_anglais.mp4")
    if args.timbre != "aucun" and args.comparaison:
        # version de comparaison : la voix XTTS brute, sans retouche de timbre
        raw, _ = place(segs, clips, total, args.tempo_max)
        alt = mix_and_mux(work, src, raw, final.with_name(final.stem + "_sans_timbre" + final.suffix))
        print(f"  (comparaison sans retouche de timbre : {alt})")
    clips = apply_timbre(work, segs, clips, ref_for, args.timbre, pitch=args.hauteur != "aucun")
    voice, notes = place(segs, clips, total, args.tempo_max)
    out = mix_and_mux(work, src, voice, final)
    print(f"\n✔ Vidéo doublée : {out}")
    print("  Piste anglaise par défaut + piste française d'origine + sous-titres anglais.")
    if notes:
        print(f"  Répliques à raccourcir pour un rendu plus naturel : {', '.join(map(str, notes))}")
    print("  Une réplique sonne mal ? Relance avec --refaire N (ex. --refaire 2,5) "
          "pour une nouvelle prise.")


def parse_redo(txt):
    if not txt:
        return set()
    if txt.strip().lower() in ("all", "tout", "toutes"):
        return {"all"}
    return {int(x) for x in re.split(r"[,\s]+", txt.strip()) if x}


def main():
    ap = argparse.ArgumentParser(
        description="Doublage anglais d'une vidéo avec la voix d'origine clonée (XTTS-v2).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare", help="télécharge, sépare la voix, transcrit et pré-traduit")
    p_syn = sub.add_parser("synth", help="génère la voix anglaise et remonte la vidéo")
    p_all = sub.add_parser("all", help="prepare + synth d'un coup")
    p_sep = sub.add_parser("separer", help="(étape interne de prepare) sépare voix et musique")
    p_tr = sub.add_parser("transcrire", help="(étape interne de prepare) transcrit et pré-traduit")
    p_tr.add_argument("--calcul", default="int8", help="précision de Whisper : int8 (défaut) ou float32")
    p_tr.add_argument("--moteur", default="faster-whisper",
                      choices=["faster-whisper", "openai-whisper", "transformers"],
                      help="moteur de transcription (défaut : faster-whisper)")
    for p in (p_prep, p_all):
        p.add_argument("source", help="URL YouTube ou chemin d'un fichier vidéo")
    for p in (p_prep, p_all, p_tr):
        p.add_argument("--whisper", default="medium",
                       help="modèle de transcription : small, medium (défaut), large-v3…")
        p.add_argument("--indice", default="",
                       help="noms propres pour aider la transcription (ex. \"Guillaume Dupont\")")
    for p in (p_syn, p_all):
        p.add_argument("--ref-debut", type=float, default=None,
                       help="début (s) d'un passage où SEULE la bonne personne parle")
        p.add_argument("--ref-fin", type=float, default=None, help="fin (s) de ce passage")
        p.add_argument("--tempo-max", type=float, default=1.3,
                       help="accélération max d'une réplique trop longue (défaut 1.3)")
        p.add_argument("--refaire", type=parse_redo, default=set(),
                       help="numéros des répliques à regénérer (ex. 2,5) ou 'tout'")
        p.add_argument("--sortie", default=None, help="fichier de sortie (défaut : doublage/video_anglais.mp4)")
        p.add_argument("--prises", type=int, default=6,
                       help="prises XTTS par réplique ; on garde la plus ressemblante (défaut 6)")
        p.add_argument("--timbre", default="aucun", choices=["openvoice", "eq", "aucun"],
                       help="retouche du timbre après XTTS : aucun (défaut, voix XTTS naturelle), "
                            "eq (égalisation seule) ou openvoice (conversion, peut sonner métallique)")
        p.add_argument("--hauteur", default="aucun", choices=["ligne", "aucun"],
                       help="aucun (défaut) : hauteur de XTTS inchangée ; ligne : chaque réplique "
                            "reprend la hauteur de l'original (traitement, peut sonner métallique)")
        p.add_argument("--sans-comparaison", dest="comparaison", action="store_false",
                       help="ne pas sortir la version « _sans_timbre » pour comparer")
    for p in (p_prep, p_syn, p_all, p_sep, p_tr):
        p.add_argument("--dossier", default="doublage", help="dossier de travail (défaut : ./doublage)")
    args = ap.parse_args()

    global FFMPEG
    FFMPEG = find_ffmpeg()
    if FFMPEG is None:
        sys.exit("✖ ffmpeg introuvable : sudo apt install ffmpeg (Linux) "
                 "ou uv pip install imageio-ffmpeg (Windows)")
    work = Path(args.dossier).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        if args.cmd == "separer":
            cmd_separer(args, work)
        elif args.cmd == "transcrire":
            cmd_transcrire(args, work)
        if args.cmd in ("prepare", "all"):
            cmd_prepare(args, work)
        if args.cmd in ("synth", "all"):
            cmd_synth(args, work)
    except ModuleNotFoundError as e:
        sys.exit(f"✖ Module Python manquant ({e.name}). As-tu activé l'environnement ?\n"
                 f"   source ~/doublage-env/bin/activate")
    except subprocess.CalledProcessError as e:
        sys.exit(f"✖ La commande a échoué (code {e.returncode}) : {' '.join(map(str, e.cmd))[:300]}")


if __name__ == "__main__":
    main()
