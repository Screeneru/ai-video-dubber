# AI Video Dubber (French → English, voice cloning)

Dub a French video into English **with the original speaker's voice**, on your own computer. It's free, needs no GPU and sends nothing to any online service: once the models are downloaded, everything runs offline.

The pipeline separates the voice from the music, transcribes and translates the speech, re-speaks every line in English with a cloned voice, lines each line up with the original lip movements, and remixes everything back into the video. The output keeps the English dub as the default audio track, plus the original French track and English subtitles.

> ⚠️ **Use responsibly.** Voice cloning a real person without their consent can be illegal and harmful. Only dub videos you have the rights to, and only clone voices of people who agreed to it. Every output file is tagged as an *unofficial AI-generated dub*.

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start — Windows (double-click)](#quick-start--windows-double-click)
- [Command line usage (Windows, Linux, macOS)](#command-line-usage-windows-linux-macos)
- [Editing the translation: `en.srt`](#editing-the-translation-ensrt)
- [Options](#options)
- [Output](#output)
- [Tips for the best result](#tips-for-the-best-result)
- [Troubleshooting](#troubleshooting)
- [Project structure](#project-structure)
- [Licenses](#licenses)
- [Acknowledgements](#acknowledgements)

---

## Features

- 🎙️ **Voice cloning**: [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) speaks the English text in the voice of the original speaker, learned from the video itself.
- 🎯 **Best-of-N takes**: each line is generated several times (6 by default). The take whose voice fingerprint (XTTS speaker embedding, cosine similarity) is closest to the original is kept.
- 👄 **Lip-sync timing**: each English line is aligned to the start and end of the original line. Overly long internal pauses are shortened, and the speed is adjusted (from −8 % up to +30 %) only when needed.
- 👥 **Several speakers**: tag lines with `[A]`, `[B]`… and each voice is cloned separately.
- 🗣️ **Pronunciation control**: `{Displayed|Spoken}` lets the subtitles show *Guillaume* while the voice says *Ghee-yohm*.
- 🎵 **Original soundtrack kept**: [Demucs](https://github.com/facebookresearch/demucs) removes the French voice and keeps the music and sound effects.
- 🎚️ **Matched loudness**: the English voice gets the same level as the French one, and the mix is limited to −1 dBFS.
- 📝 **Automatic transcription and pre-translation** with Whisper, running locally (no translation API), with several fallback engines.
- 🔁 **Incremental**: fix a line in `en.srt` and re-run. Only the changed lines are regenerated; everything else comes from the cache.
- 🪟 **No-terminal mode for Windows**: three `.bat` files install everything and run the pipeline with a log file.

## How it works

```mermaid
flowchart LR
    A[Video<br/>file or URL] --> B[Demucs<br/>voice / music separation]
    B -->|voix_fr.wav| C[Whisper<br/>FR transcription +<br/>EN pre-translation]
    B -->|musique.wav| G
    C --> D[en.srt<br/>review & edit ✍️]
    D --> E[XTTS-v2<br/>cloned voice, N takes]
    E --> F[Pick most similar take<br/>+ lip-sync timing]
    F --> G[Mix with music<br/>+ loudness match]
    G --> H[Video_EN.mp4<br/>EN dub + FR track + EN subs]
```

| Step | Tool | What happens |
|------|------|--------------|
| 1. Fetch | `yt-dlp` (optional) | Downloads the video, or uses a local file. |
| 2. Separate | Demucs `htdemucs` | Splits the audio into `voix_fr.wav` (speech) and `musique.wav` (everything else). |
| 3. Transcribe | Whisper | Writes `fr.srt` (French) and `en.srt` (English pre-translation with timestamps). |
| 4. Review | you | Fix the English text in `en.srt`. This is where the quality is made. |
| 5. Clone voice | XTTS-v2 | Builds a reference sample per speaker from their own lines, then generates N takes per line. |
| 6. Select | XTTS speaker encoder | Keeps the take that fits the original duration and sounds most like the original speaker. |
| 7. Place | NumPy + ffmpeg `atempo` | Trims silences, shortens long pauses, aligns each line to the original timing. |
| 8. Mix & mux | ffmpeg | Remixes with the music bed and writes the final video with 2 audio tracks and subtitles. |

## Requirements

- **OS**: Windows 10/11, Linux or macOS
- **Python**: 3.12 (the Windows launcher installs it for you through [uv](https://github.com/astral-sh/uv))
- **Disk**: about 5 GB (PyTorch, XTTS-v2 ~1.8 GB, Whisper, Demucs)
- **RAM**: 8 GB minimum, 16 GB recommended
- **Internet**: only for the first run (Python packages and about 3 GB of models: XTTS-v2, Whisper, Demucs) and for YouTube URLs. After that, everything runs offline.
- **GPU**: not needed. Everything runs on CPU; a 30-second clip takes roughly 5 to 15 minutes.
- **ffmpeg**: either on your `PATH`, or provided automatically by the `imageio-ffmpeg` package

Main Python packages: `torch`, `torchaudio`, `coqui-tts`, `faster-whisper`, `openai-whisper`, `demucs`, `scipy`, `numpy`, `soundfile`, `imageio-ffmpeg` (and `yt-dlp[default]` + `deno` for YouTube URLs).

## Quick start — Windows (double-click)

1. Download this repository (**Code → Download ZIP**) and unzip it, for example to `C:\Users\you\Videos\dubber`.
2. Drop your French video (`.mp4`, `.mkv`, `.mov`, `.webm`…) into that folder. The most recently added video is the one processed.
3. *(Optional)* Create `indice.txt` with the proper names spoken in the video (e.g. `Guillaume Dupont, Rennes`). This helps Whisper spell them correctly.
4. Double-click **`1_preparer.bat`**.
   - The first run installs `uv`, Python 3.12 and all dependencies into a local `env\` folder (about 10 to 20 minutes).
   - It then separates the voice and writes `travail\fr.srt` and `travail\en.srt`.
5. Open **`travail\en.srt`** in a text editor and correct the English translation (see [Editing the translation](#editing-the-translation-ensrt)).
6. Double-click **`2_doubler.bat`**. The dubbed video appears next to the original as **`<name>_EN.mp4`**.

Prefer one click with the automatic translation? Use **`3_doublage_complet.bat`**, which runs both steps in a row.

Everything printed on screen is also written to `journal.txt`. When a step finishes, an `etape_ok.txt` file (success) or an `erreur.txt` file (failure) is created.

> On first use, XTTS-v2 asks you to accept the [Coqui Public Model License](https://coqui.ai/cpml) (non-commercial). The launcher sets `COQUI_TOS_AGREED=1`, which means you accept it.

## Command line usage (Windows, Linux, macOS)

```bash
# 1. Install (CPU build of PyTorch)
python -m venv env && source env/bin/activate        # Windows: env\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install coqui-tts faster-whisper openai-whisper demucs scipy soundfile imageio-ffmpeg
pip install "transformers==5.0.0" six                    # XTTS-v2 breaks with newer transformers
pip install "yt-dlp[default]" deno                     # only for YouTube URLs

# 2. Prepare: separation + transcription + pre-translation
python doublage_en.py prepare my_video.mp4 --indice "Guillaume Dupont"
#   or: python doublage_en.py prepare "https://www.youtube.com/watch?v=..."

# 3. Edit doublage/en.srt, then synthesize and remix
python doublage_en.py synth --sortie my_video_EN.mp4

# Or everything in one go (automatic translation, no review)
python doublage_en.py all my_video.mp4
```

The working folder (`./doublage` by default, `--dossier` to change it) keeps every intermediate file, so you can edit `en.srt` and re-run `synth` as many times as you like.

> The command-line messages are in French. The options are listed in English below.

## Editing the translation: `en.srt`

> ℹ️ The automatic translation comes from Whisper's built-in `translate` mode, running locally. It is literal and does not take line length into account, so reviewing it is where most of the quality comes from. You can rewrite the English yourself, or ask any translator or AI assistant and paste the result into `en.srt`, keeping the timestamps.

`en.srt` is a standard subtitle file. Keep the timestamps and change the text:

```srt
1
00:00:00,500 --> 00:00:03,200
[A] Hi, I'm {Guillaume|Ghee-yohm}, and today we're testing the new bike.

2
00:00:03,600 --> 00:00:05,100
[B] {No, it's mine.|No it's mine.}
```

| Markup | Meaning |
|--------|---------|
| `[A]`, `[B]`… at the start of a line | Who speaks. Each tag gets its own cloned voice, built from that speaker's own lines. Lines without a tag use a shared reference. |
| `{Displayed\|Spoken}` | The subtitles show the first part, the voice says the second. Use it for names and brands (`{Lebrun\|Luh-brun}`), or to remove a comma and its pause from the speech while keeping it in the subtitles. |

Writing tips:

- Keep each English line **about as long as the French one**. If a line is too long, the log flags it with `⚠ trop long` and you should shorten it.
- Spell numbers, acronyms and URLs the way they should be spoken (`dot F R`, `twenty-five`).
- Punctuation drives the delivery: `!` sounds energetic, and every comma adds a pause.

A complete example is in [`examples/en.example.srt`](examples/en.example.srt).

## Options

### `prepare` / `all`

| Option | Default | Description |
|--------|---------|-------------|
| `source` | — | Video file path or YouTube URL |
| `--whisper` | `medium` | Whisper model: `small`, `medium`, `large-v3`… |
| `--indice` | — | Proper names that help the transcription |
| `--dossier` | `doublage` | Working folder |

### `synth` / `all`

| Option | Default | Description |
|--------|---------|-------------|
| `--prises N` | `6` | Takes generated per line; the most similar one is kept |
| `--refaire 2,5` / `tout` | — | Regenerate these lines (or all of them) from scratch |
| `--tempo-max` | `1.3` | Maximum speed-up allowed for a line that is too long |
| `--ref-debut` / `--ref-fin` | — | Seconds of a passage where **only** the main speaker talks, used as the voice reference |
| `--sortie` | `doublage/video_anglais.mp4` | Output file (`.mp4`, or `.mkv` if the video codec requires it) |
| `--timbre` | `aucun` | Extra timbre processing: `aucun` (none, the most natural), `eq` (spectral EQ toward the original voice colour), `openvoice` (OpenVoice v2 tone conversion) |
| `--hauteur` | `aucun` | `ligne` shifts each line to the original line's average pitch (formants preserved) |
| `--sans-comparaison` | — | With `--timbre` enabled, skip the extra `_sans_timbre` output |

> 💡 In listening tests, the raw XTTS voice (the default) sounded the most natural. `openvoice` and `--hauteur ligne` measurably bring timbre and pitch closer to the original, but they can add a metallic tone, so they are off by default.

## Output

`<name>_EN.mp4` (or the file given with `--sortie`) contains:

| Stream | Content |
|--------|---------|
| Video | Original video, copied without re-encoding |
| Audio 1 (default) | English AI dub, `language=eng` |
| Audio 2 | Original French audio, `language=fra` |
| Subtitles | English (`mov_text` in MP4, `srt` in MKV), off by default |

Intermediate files in the working folder:

| File | Description |
|------|-------------|
| `voix_fr.wav`, `musique.wav` | Demucs stems |
| `fr.srt`, `en.srt` | Transcription and editable translation |
| `ref_A.wav`, `ref_B.wav`, `ref.wav` | Voice references used for cloning |
| `tts/*.wav`, `tts/*.choix` | Cached takes and which take was chosen |
| `voix_en.wav`, `mix_en.wav` | Final English voice track and full mix |

## Tips for the best result

- **The clean speech matters more than its length.** 10 to 30 seconds of the speaker alone, without music or other voices, gives the best clone. If the video has a cleaner passage, point to it with `--ref-debut` / `--ref-fin`.
- **Review `en.srt`.** Whisper's translation is literal. A natural, line-by-line translation of the same length improves both the meaning and the lip-sync.
- **Re-roll bad lines.** XTTS is non-deterministic. If one line sounds off, run `synth --refaire 4` for a fresh set of takes on that line only.
- **Short answers between two people** (`Yes!`, `No.`) are hard to clone from very little audio. The log warns you when a speaker has less than 3 seconds of reference.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Whisper crashes (`0xC0000005`, access violation) on Windows | CTranslate2 (faster-whisper) is not compatible with some CPUs. `prepare` falls back automatically to faster-whisper `float32`, then `openai-whisper`, then `transformers`. |
| XTTS fails with `get_seq_length`, `isin_mps_friendly` or `cannot import name … from 'transformers'` | Recent `transformers` versions break XTTS. Install `transformers==5.0.0` (or `4.57.6`). The Windows launcher does this automatically. |
| `ModuleNotFoundError: six` (or another module) | `pip install six`. The launcher installs missing modules and retries automatically. |
| `ffmpeg introuvable` | Install ffmpeg (`sudo apt install ffmpeg`, `brew install ffmpeg`) or `pip install imageio-ffmpeg`. |
| YouTube download fails | `pip install -U "yt-dlp[default]" deno`, or download the video yourself and pass the file. |
| A line overlaps the next one or misses the lips | Shorten it in `en.srt`. The log line `⚠ trop long : raccourcis cette réplique` tells you which one. |
| The voice sounds like the wrong person | The reference contains other voices or music. Use `--ref-debut` / `--ref-fin` on a clean passage, or tag the speakers with `[A]` / `[B]`. |

## Project structure

```
.
├── doublage_en.py            # the whole pipeline (prepare / synth / all)
├── lanceur.py                # Windows launcher: install, run steps, log to journal.txt
├── 1_preparer.bat            # install + separation + transcription
├── 2_doubler.bat             # voice synthesis + remix
├── 3_doublage_complet.bat    # both steps in a row
├── contraintes.txt           # pip constraints (PyTorch 2.8 CPU)
├── examples/
│   └── en.example.srt        # annotated translation example
├── LICENSE
└── README.md
```

To make `3_doublage_complet.bat` pause for a human-reviewed translation, set the `ATTENTE_RELECTURE=30` environment variable. The launcher then waits up to 30 minutes for `travail\en_relu.srt` followed by `travail\go.txt`, before it continues with the automatic translation.

## Licenses

- **This code** is released under the [MIT License](LICENSE).
- **XTTS-v2** model weights are under the [Coqui Public Model License](https://coqui.ai/cpml), which allows **non-commercial use only**. Videos dubbed with XTTS-v2 therefore cannot be used commercially.
- Whisper (MIT), Demucs (MIT), OpenVoice v2 (MIT) and ffmpeg (LGPL/GPL) keep their own licenses.
- You are responsible for having the rights to the videos you process and the consent of the people whose voices you clone.

## Acknowledgements

- [Coqui TTS / XTTS-v2](https://github.com/idiap/coqui-ai-TTS) for multilingual voice cloning
- [OpenAI Whisper](https://github.com/openai/whisper) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech recognition
- [Demucs](https://github.com/facebookresearch/demucs) for source separation
- [OpenVoice](https://github.com/myshell-ai/OpenVoice) for optional tone colour conversion
- [ffmpeg](https://ffmpeg.org/), [uv](https://github.com/astral-sh/uv) and [yt-dlp](https://github.com/yt-dlp/yt-dlp)
