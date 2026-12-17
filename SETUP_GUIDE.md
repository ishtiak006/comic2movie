# Setup guide (step by step)

## A. One-time setup on Kaggle (free GPU)

1. Sign in at https://www.kaggle.com and verify your phone number (**profile picture → Settings → Phone Verification**). Without this, the GPU stays locked.
2. Go to https://github.com/ishtiak006/comic2movie, open `notebooks/kaggle_run.ipynb`, and click the **Download raw file** button.
3. On Kaggle: **+ Create → New Notebook → File → Import Notebook →** upload `kaggle_run.ipynb`.
4. In the right panel (**Session options**):
   - **Accelerator:** GPU T4 x2
   - **Internet:** On
5. *(Optional, for the AI shot list)* Get a free Gemini API key at https://aistudio.google.com/apikey.
   In the Kaggle notebook: **Add-ons → Secrets → Add secret**. Name it `GEMINI_API_KEY`, paste the key, and tick the box to attach it.
6. Click **Run All**. After 3–5 minutes, the last cell shows
   `Running on public URL: https://xxxxxxxx.gradio.live`. Open that link.

## B. Making a movie in the app

1. **Tab 1 · Project & comic:** type a project name (e.g. `episode1`) → **Create / open project**.
   Upload the comic → **Read comic**. Check the red boxes around the panels.
   - Manga? Tick **Manga (read right → left)** first.
   - Sequel? Pick the earlier project in **Continue from previous movie**.
2. **Tab 2 · Characters:** add each main character's name, a voice and 1–3 clear images.
3. **Tab 3 · Shot list:** check the dialogue. The format is `Hero: Let's go! | Narrator: Meanwhile...`.
   - Optional: **✨ Let AI write the shot list** (needs the Gemini key), then review it.
   - Press **Save shot list** after any change.
4. **Tab 4 · Make movie:** keep the engine on `auto`, choose 1080, then **🎬 Make movie**.
   Download the MP4 when it's done.

**Tips**
- Start with 1–3 pages. Each AI shot takes several minutes on the free GPU.
- Changed one shot? Press **Make movie** again. Only changed shots are re-animated.
- Kaggle gives about 30 GPU hours per week. Stop the notebook when you're finished.
- Files disappear when the Kaggle session ends. Download your movie, or use **Save Version** to keep the projects folder for a sequel.

## C. If something goes wrong
Copy the red error text from the Kaggle cell (the last 20–30 lines) and send it to Claude. Common fixes:

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Use engine `ltx` with fewer steps, or `cogvideox` |
| No public link appears | Check that Internet is **On** in Session options |
| Voices are silent | Internet is off (Edge TTS needs internet) |
| Shot shows "fell back to camera-move" | The AI model failed on that shot. Send the error from the cell output |

## D. Later: your own PC with an NVIDIA GPU
1. Install Python 3.11 (Anaconda is fine) and ffmpeg.
2. Install PyTorch with CUDA from https://pytorch.org.
3. Run:
```
git clone https://github.com/ishtiak006/comic2movie.git
cd comic2movie
pip install -r requirements-gpu.txt
python app.py
```
