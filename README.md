# 🎬 Comic2Movie

Turn a comic book into a short animated movie with voices, subtitles and music, using only free tools.

- **Input:** PDF, CBZ/ZIP, CBR or page images, plus optional character reference images
- **Output:** MP4 movie (720p or 1080p) with voices, subtitles and optional music
- **Sequels:** "Continue from previous movie" reuses the characters and fades in from the last frame
- **Runs on:** free Kaggle GPU (recommended), Google Colab, or any NVIDIA PC. Without a GPU it still makes a "motion comic" with smooth camera moves.

👉 **Beginners: read [SETUP_GUIDE.md](SETUP_GUIDE.md).**

## How it works

| Step | What happens | Tool (all free) |
|---|---|---|
| 1 | Read pages | PyMuPDF, Pillow |
| 2 | Find panels and reading order (also manga right→left) | OpenCV gutter detection |
| 3 | Read speech bubbles | EasyOCR |
| 4 | Shot list: who says what, camera, motion | Rules, or Gemini free tier (optional) |
| 5 | Clean 16:9 keyframe, speech bubbles removed | LaMa (GPU) / OpenCV (CPU) |
| 6 | Animate each shot | LTX-Video, Wan 2.2 or CogVideoX (GPU), or camera moves (CPU) |
| 7 | Voices + subtitles | Edge TTS (English, Bangla, Hindi…) |
| 8 | Music | Your file, or MusicGen |
| 9 | Upscale + join | ffmpeg Lanczos, or Real-ESRGAN |

Every step is saved inside `projects/<name>/`. If Kaggle stops halfway, run again and it continues from where it stopped.

## Quick start

**Kaggle (free GPU):** import `notebooks/kaggle_run.ipynb`, turn on GPU T4 x2 and Internet, then click Run All.

**Your own computer:**
```bash
pip install -r requirements.txt          # CPU only
pip install -r requirements-gpu.txt      # with an NVIDIA GPU
python app.py                            # opens http://127.0.0.1:7860
```

**Command line:**
```bash
python cli.py make comic.pdf --name episode1
python cli.py make ch2.pdf --name episode2 --continue-from episode1 --backend ltx
```

## Animation engines

| Engine | Needs | Speed on Kaggle T4 | Notes |
|---|---|---|---|
| `kenburns` | CPU | seconds | Zoom/pan camera moves. Always works, and is used as a backup |
| `ltx` | GPU | ~3–8 min per shot | Default on GPU |
| `wan` | GPU | ~10–20 min per shot | Best quality, slowest |
| `cogvideox` | GPU | ~10–15 min per shot | Low memory, 8 fps (smoothed) |

If an AI engine fails on a shot, that shot falls back to `kenburns` automatically, so the movie always finishes.

## Settings
Edit `config.yaml` (resolution, voices, default engine, steps, Gemini model…).

## Licence notes
Converting comics you don't own is fine for personal tests only. Model licences: LTX-Video (LTX license), Wan 2.2 (Apache 2.0), CogVideoX (CogVideoX license).
