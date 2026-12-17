"""Comic2Movie web app (Gradio). Run:  python app.py   (add --share on Kaggle/Colab)"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import gradio as gr

from c2m import pipeline
from c2m.animate import BACKENDS
from c2m.characters import VOICES, add_character, remove_character
from c2m.config import LANGUAGES, apply_language, deep_merge, has_gpu, load_config
from c2m.project import Project
from c2m.story import CAMERAS, dialogue_to_text, estimate_duration, text_to_dialogue

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
for _n in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
    logging.getLogger(_n).setLevel(logging.WARNING)
CFG = load_config()
SHOT_COLS = ["id", "page", "dialogue (Speaker: words | ...)", "camera", "seconds", "motion prompt", "description"]


# ---------------------------------------------------------------- helpers
def _proj(name: str) -> Project:
    if not name:
        raise gr.Error("Create or open a project first (tab 1).")
    return Project(Path(CFG["projects_dir"]) / name)


def _cfg(proj: Project, extra: dict | None = None) -> dict:
    """Global settings + this project's language + any per-run changes."""
    cfg = deep_merge(CFG, {"language": proj.state.get("language", CFG.get("language", "en"))})
    cfg = deep_merge(cfg, extra or {})
    return apply_language(cfg)


def _projects():
    return Project.list_all(CFG["projects_dir"])


def _shot_rows(proj: Project):
    return [[s["id"], s["page"] + 1, dialogue_to_text(s["dialogue"]), s["camera"], s["duration"],
             s["motion_prompt"], s.get("description", "")] for s in proj.state["shots"]]


def _panel_gallery(proj: Project):
    return [(s["image"], f"{s['id']}  (page {s['page']+1})") for s in proj.state["shots"]]


def _char_rows(proj: Project):
    return [[c["name"], c.get("voice", ""), len(c.get("images", [])), c.get("description", "")]
            for c in proj.state["characters"]]


def _char_gallery(proj: Project):
    return [(c["images"][0], c["name"]) for c in proj.state["characters"] if c.get("images")]


def _everything(proj: Project):
    prev = proj.state.get("previews", [])
    video = str(proj.final_video) if proj.final_video.exists() else None
    return (proj.root.name, f"Project: **{proj.root.name}**", prev, _panel_gallery(proj), _shot_rows(proj),
            _char_rows(proj), _char_gallery(proj), video)


# ---------------------------------------------------------------- actions
def open_project(new_name, existing, continue_from):
    name = (new_name or "").strip() or existing
    if not name:
        raise gr.Error("Type a new project name or pick an existing one.")
    proj = pipeline.new_project(CFG, name, continue_from or None)
    return (*_everything(proj), gr.update(choices=_projects(), value=proj.root.name),
            gr.update(choices=[""] + _projects()))


def read_comic(pname, files, rtl, language, pages, progress=gr.Progress()):
    proj = _proj(pname)
    if not files:
        raise gr.Error("Upload a comic file (PDF, CBZ, ZIP or images).")
    paths = [f if isinstance(f, str) else f.name for f in files]
    proj.state["language"] = language
    proj.state["pages_spec"] = pages or ""
    proj.save()
    cfg = _cfg(proj, {"comic": {"reading_order": "rtl" if rtl else "ltr", "pages": pages or ""}})
    pipeline.read_comic(proj, paths, cfg, progress)
    return _everything(proj)


def save_shots(pname, rows):
    proj = _proj(pname)
    if hasattr(rows, "values"):  # pandas DataFrame
        rows = rows.values.tolist()
    by_id = {s["id"]: s for s in proj.state["shots"]}
    keep = []
    for r in rows:
        if not r or not r[0] or r[0] not in by_id:
            continue
        s = by_id[r[0]]
        s["dialogue"] = text_to_dialogue(str(r[2] or ""))
        s["camera"] = r[3] if r[3] in CAMERAS else s["camera"]
        try:
            s["duration"] = max(1.0, float(r[4]))
        except (TypeError, ValueError):
            s["duration"] = estimate_duration(s["dialogue"], _cfg(proj))
        s["motion_prompt"] = str(r[5] or "")
        s["description"] = str(r[6] or "")
        keep.append(s)
    proj.state["shots"] = keep  # deleting a row removes that shot
    proj.save()
    return _shot_rows(proj), f"Saved {len(keep)} shots."


def ai_shots(pname, key, progress=gr.Progress()):
    proj = _proj(pname)
    if key and key.strip():
        os.environ["GEMINI_API_KEY"] = key.strip()
    pipeline.ai_enhance(proj, _cfg(proj), progress)
    return _shot_rows(proj), "AI shot list ready. Check and edit it, then press Save."


def add_char(pname, name, voice, desc, images):
    proj = _proj(pname)
    paths = [f if isinstance(f, str) else f.name for f in (images or [])]
    add_character(proj, name, paths, voice, desc)
    return _char_rows(proj), _char_gallery(proj)


def del_char(pname, name):
    proj = _proj(pname)
    remove_character(proj, name)
    return _char_rows(proj), _char_gallery(proj)


def render(pname, backend, height, steps, remove_mode, subtitles, music, ai_music, ai_upscale,
           progress=gr.Progress()):
    proj = _proj(pname)
    cfg = _cfg(proj, {
        "animate": {"backend": backend, "steps": int(steps)},
        "video": {"output_height": int(height)},
        "text": {"remove": remove_mode},
        "audio": {"subtitles": bool(subtitles)},
        "upscale": {"ai": bool(ai_upscale)},
    })
    music_path = music if isinstance(music, str) or music is None else music.name
    out = pipeline.render(proj, cfg, progress, music_file=music_path, ai_music=bool(ai_music))
    fails = [s["id"] for s in proj.state["shots"] if s.get("clip_backend") != pipeline.resolve(backend)]
    note = f"Done. {len(fails)} shot(s) fell back to camera-move animation: {', '.join(fails)}" if fails else "Done."
    return out, out, note


# ---------------------------------------------------------------- UI
def build_ui():
    gpu = "GPU found ✅" if has_gpu() else "No GPU: AI animation off, camera-move mode only"
    with gr.Blocks(title="Comic2Movie") as demo:
        pname = gr.State("")
        gr.Markdown(f"# 🎬 Comic2Movie\nTurn a comic into a short animated movie. {gpu}")
        status = gr.Markdown("No project open.")

        with gr.Tab("1 · Project & comic"):
            with gr.Row():
                new_name = gr.Textbox(label="New project name", placeholder="e.g. episode1")
                existing = gr.Dropdown(label="…or open existing", choices=_projects(), allow_custom_value=True)
                cont = gr.Dropdown(label="Continue from previous movie (sequel)", choices=[""] + _projects(),
                                   value="", allow_custom_value=True)
            open_btn = gr.Button("Create / open project", variant="primary")
            gr.Markdown("---")
            files = gr.File(label="Comic file(s): PDF, CBZ, ZIP or page images", file_count="multiple")
            with gr.Row():
                language = gr.Dropdown(label="Comic language (text reading + voices)",
                                       choices=[(v["name"], k) for k, v in LANGUAGES.items()],
                                       value=CFG.get("language", "en"))
                pages = gr.Textbox(label="Pages to use (optional)", placeholder="e.g. 2-7  (one story = one episode)")
                rtl = gr.Checkbox(label="Manga (read right → left)")
            read_btn = gr.Button("Read comic: find panels and text", variant="primary")
            previews = gr.Gallery(label="Detected panels (red boxes)", columns=3, height=420)

        with gr.Tab("2 · Characters"):
            gr.Markdown("Add each main character with 1–3 clear reference images. Used for voices, "
                        "AI shot writing and sequels.")
            with gr.Row():
                c_name = gr.Textbox(label="Name")
                c_voice = gr.Dropdown(label="Voice", choices=VOICES, value=VOICES[0])
                c_desc = gr.Textbox(label="Short description (optional)", placeholder="tall boy, red jacket")
            c_imgs = gr.File(label="Reference images", file_count="multiple", file_types=["image"])
            with gr.Row():
                c_add = gr.Button("Add / update character", variant="primary")
                c_del = gr.Button("Remove character (by name)")
            c_table = gr.Dataframe(headers=["name", "voice", "images", "description"], type="array",
                                   interactive=False)
            c_gallery = gr.Gallery(label="Character bank", columns=6, height=200)

        with gr.Tab("3 · Shot list"):
            gr.Markdown("Each panel becomes one shot. Edit dialogue as `Name: words | Name2: words`. "
                        f"Camera: {', '.join(CAMERAS)}. Delete a row to drop a shot. Press **Save** after editing.")
            with gr.Row():
                g_key = gr.Textbox(label="Gemini API key (free, optional)", type="password",
                                   placeholder="leave empty if set in Kaggle Secrets")
                ai_btn = gr.Button("✨ Let AI write the shot list")
            shots = gr.Dataframe(headers=SHOT_COLS, type="array", interactive=True, wrap=True)
            with gr.Row():
                save_btn = gr.Button("Save shot list", variant="primary")
                shot_msg = gr.Markdown()
            panel_gallery = gr.Gallery(label="Panels", columns=5, height=300)

        with gr.Tab("4 · Make movie"):
            with gr.Row():
                backend = gr.Dropdown(label="Animation engine", choices=BACKENDS, value="auto",
                                      info="auto = LTX-Video on GPU, camera moves on CPU")
                height = gr.Dropdown(label="Output", choices=[720, 1080], value=1080)
                steps = gr.Slider(10, 50, value=CFG["animate"]["steps"], step=1, label="AI quality steps")
            with gr.Row():
                remove_mode = gr.Radio(["bubble", "text", "none"], value=CFG["text"]["remove"],
                                       label="Remove speech bubbles from frames")
                subs = gr.Checkbox(value=True, label="Burn subtitles")
                ai_up = gr.Checkbox(value=False, label="AI upscale (Real-ESRGAN, slow)")
            with gr.Row():
                music = gr.File(label="Background music (optional)", file_types=["audio"])
                ai_music = gr.Checkbox(label="Compose music with AI (MusicGen)")
            go = gr.Button("🎬 Make movie", variant="primary", size="lg")
            note = gr.Markdown()
            video = gr.Video(label="Your movie")
            dl = gr.File(label="Download")

        everything = [pname, status, previews, panel_gallery, shots, c_table, c_gallery, video]
        open_btn.click(open_project, [new_name, existing, cont], everything + [existing, cont])
        read_btn.click(read_comic, [pname, files, rtl, language, pages], everything)
        c_add.click(add_char, [pname, c_name, c_voice, c_desc, c_imgs], [c_table, c_gallery])
        c_del.click(del_char, [pname, c_name], [c_table, c_gallery])
        save_btn.click(save_shots, [pname, shots], [shots, shot_msg])
        ai_btn.click(ai_shots, [pname, g_key], [shots, shot_msg])
        go.click(render, [pname, backend, height, steps, remove_mode, subs, music, ai_music, ai_up],
                 [video, dl, note])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public link (needed on Kaggle/Colab)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    Path(CFG["projects_dir"]).mkdir(parents=True, exist_ok=True)
    build_ui().queue().launch(share=a.share, server_port=a.port, allowed_paths=[CFG["projects_dir"]])
