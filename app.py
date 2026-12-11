import os, json, uuid, asyncio, requests, subprocess
import numpy as np
from scipy.io.wavfile import write as write_wav
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import edge_tts

os.makedirs("output", exist_ok=True)
BIBLE_FILE = "series_bible.json"

def load_bible():
    if os.path.exists(BIBLE_FILE):
        with open(BIBLE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"episoden": []}

def save_bible(data):
    with open(BIBLE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/files", StaticFiles(directory="output"), name="files")
JOBS = {}

class EpisodeRequest(BaseModel):
    groq_key: str
    season: int
    episode: int
    idea: str
    char_name: str = "Gōki-En"
    char_desc: str = ""
    style: str = "shonen battle anime style, baki and dragon ball z inspired, 8k masterpiece"
    acts: int = 4

def create_anime_intro_audio(filename, duration=8):
    sr = 44100
    t = np.linspace(0, duration, int(sr * duration), False)
    notes = [110.0, 110.0, 130.81, 146.83, 164.81, 146.83, 130.81, 98.0]
    beat = np.zeros_like(t)
    step = sr // 2
    for i in range(0, len(t), step):
        freq = notes[(i // step) % len(notes)]
        seg_t = t[i:i+step] - t[i]
        wave = 0.4 * np.sin(2 * np.pi * freq * seg_t) + 0.25 * np.sign(np.sin(2 * np.pi * (freq * 2) * seg_t))
        drum = 0.5 * np.exp(-15 * (seg_t % 0.5)) * np.sin(2 * np.pi * 65 * seg_t)
        beat[i:i+step] = (wave + drum) * np.exp(-1.2 * (seg_t % 0.5))
    beat = np.int16(beat / np.max(np.abs(beat)) * 28000)
    write_wav(filename, sr, beat)

async def generate_voice_line(text, speaker_role, out_mp3):
    voices = {
        "hero": ("de-DE-KillianNeural", "-12Hz", "+5%"),
        "villain": ("de-DE-ConradNeural", "-5Hz", "+10%"),
        "ally": ("de-DE-KatjaNeural", "+4Hz", "+2%"),
        "master": ("de-DE-ConradNeural", "-18Hz", "-8%")
    }
    voice, pitch, rate = voices.get(speaker_role, voices["hero"])
    communicate = edge_tts.Communicate(text, voice, pitch=pitch, rate=rate)
    await communicate.save(out_mp3)

def call_groq(key, prompt):
        groq_endpoint = "https://api.groq.com/openai/v1/chat/completions"
    res = requests.post(
        groq_endpoint,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": prompt}]}
    ).json()

    raw = res["choices"][0]["message"]["content"]
    return json.loads(raw[raw.find("{"):raw.rfind("}")+1])
async def produce_episode_task(job_id, req: EpisodeRequest):
    try:
        bible = load_bible()
        past_summary = " | ".join(bible["episoden"][-5:]) if bible["episoden"] else "Erste Folge der Serie."
        JOBS[job_id] = {"status": "running", "step": "1/4: Schreibe Solo-Leveling-Drehbuch & Dialoge..."}

        prompt = f"""Du bist ein japanischer Top-Anime-Regisseur (Stil: Solo Leveling & One Piece). Erstelle Staffel {req.season}, Folge {req.episode} zur Idee: "{req.idea}". Hauptfigur: {req.char_name} ({req.char_desc}). Bisherige Handlung: {past_summary}. Keine Erzähler-Stimme! Nur echte Charakter-Dialoge (hero, villain, ally, master) und Kämpfe mit extremem Cliffhanger am Ende. Antworte NUR als JSON mit {req.acts} Szenen: {{"titel": "Episodentitel", "zusammenfassung": "1 Satz für Serien-Bibel", "szenen": [{{"nr": 1, "rolle": "hero", "sprecher": "{req.char_name}", "dialog": "Gesprochener Satz auf Deutsch", "bild_prompt": "Detailed English 1080p anime keyframe prompt"}}]}}"""
        script = call_groq(req.groq_key, prompt)
        clip_files = []
                img_base = "".join(["https://", "image.", "pollinations.", "ai", "/prompt/"])


        JOBS[job_id]["step"] = "2/4: Produziere Anime-Opening & Titelsong..."
        op_wav, op_img, op_mp4 = f"output/{job_id}_op.wav", f"output/{job_id}_op.jpg", f"output/{job_id}_op.mp4"
        create_anime_intro_audio(op_wav, duration=8)
        op_url = img_base + requests.utils.quote(req.style + ", " + req.char_desc + ", epic anime opening title screen") + "?width=1920&height=1080&seed=777&nologo=true"
        with open(op_img, "wb") as f:
            f.write(requests.get(op_url).content)
        subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", op_img, "-i", op_wav, "-vf", "scale=1920:1080,zoompan=z='min(zoom+0.0015,1.15)':d=240:s=1920x1080", "-c:v", "libx264", "-t", "8", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", op_mp4], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_files.append(op_mp4)

        for idx, s in enumerate(script["szenen"]):
            JOBS[job_id]["step"] = f"3/4: Rendere Szene {idx+1}/{len(script['szenen'])} ({s['sprecher']})..."
            img_path, aud_path, vid_path = f"output/{job_id}_s{idx}.jpg", f"output/{job_id}_s{idx}.mp3", f"output/{job_id}_s{idx}.mp4"
            full_p = f"{req.style}, {req.char_desc}, {s['bild_prompt']}"
            img_u = img_base + requests.utils.quote(full_p) + f"?width=1920&height=1080&seed={1000+idx}&nologo=true"
            with open(img_path, "wb") as f:
                f.write(requests.get(img_u).content)
            await generate_voice_line(s["dialog"], s.get("rolle", "hero"), aud_path)
            subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", aud_path, "-vf", "scale=1920:1080,zoompan=z='min(zoom+0.001,1.12)':d=300:s=1920x1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", vid_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            clip_files.append(vid_path)

        JOBS[job_id]["step"] = "4/4: Schneide fertige 1080p MP4-Episode..."
        list_txt, final_mp4 = f"output/{job_id}_list.txt", f"output/{job_id}_FINAL.mp4"
        with open(list_txt, "w") as f:
            for c in clip_files:
                f.write(f"file '{os.path.abspath(c)}'\n")
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", final_mp4], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        bible["episoden"].append(f"S0{req.season}E0{req.episode} ({script['titel']}): {script['zusammenfassung']}")
        save_bible(bible)
        JOBS[job_id] = {"status": "done", "video_file": f"{job_id}_FINAL.mp4", "script": script}
    except Exception as e:
        JOBS[job_id] = {"status": "error", "error": str(e)}

@app.get("/")
def health():
    return {"status": "NOVA ENGINE ONLINE"}

@app.post("/produce")
async def start_job(req: EpisodeRequest, bg: BackgroundTasks):
    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {"status": "running", "step": "Initialisiere Server..."}
    bg.add_task(produce_episode_task, job_id, req)
    return {"job_id": job_id}

@app.get("/status/{job_id}")
def get_status(job_id: str):
    return JOBS.get(job_id, {"status": "not_found"})
