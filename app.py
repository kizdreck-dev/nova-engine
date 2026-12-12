import os, json, uuid, time, asyncio, requests, subprocess
import numpy as np
from scipy.io.wavfile import write as write_wav
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import edge_tts

os.makedirs("output", exist_ok=True)
BIBLE_FILE = "series_bible.json"
NIGHT_STATE_FILE = "night_autopilot.json"

def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/files", StaticFiles(directory="output"), name="files")

JOBS = {}
CHAT_JOBS = {}
NIGHT_RUNNING = False

class ChatRequest(BaseModel):
    groq_key: str
    model: str = "openai/gpt-oss-120b"
    messages: list

class EpisodeRequest(BaseModel):
    groq_key: str
    season: int
    episode: int
    idea: str
    char_name: str = "Gōki-En"
    char_desc: str = ""
    style: str = "shonen battle anime style, baki and dragon ball z inspired, 8k masterpiece"
    acts: int = 4

class NightAutopilotRequest(BaseModel):
    groq_key: str
    char_name: str = "Gōki-En"
    char_desc: str = ""
    style: str = "shonen battle anime style, baki and dragon ball z inspired, 8k masterpiece"
    max_episodes: int = 5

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
        "hero": ("de-DE-FlorianMultilingualNeural", "+0Hz", "+3%"),
        "villain": ("de-DE-ConradNeural", "-2Hz", "+0%"),
        "ally": ("de-DE-SeraphinaMultilingualNeural", "+0Hz", "+2%"),
        "master": ("de-DE-KillianNeural", "-3Hz", "-4%")
    }
    voice, pitch, rate = voices.get(speaker_role, voices["hero"])
    communicate = edge_tts.Communicate(text, voice, pitch=pitch, rate=rate)
    await communicate.save(out_mp3)


def call_groq_raw(key, messages, model="openai/gpt-oss-120b"):
    groq_endpoint = "".join(["https://", "api.", "groq.", "com", "/openai/v1/chat/completions"])
    res = requests.post(
        groq_endpoint,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages},
        timeout=90
    ).json()
    if "error" in res:
        raise Exception(res["error"].get("message", "Groq API Fehler"))
    return res["choices"][0]["message"]["content"]


def call_groq_json(key, prompt):
    raw = call_groq_raw(key, [{"role": "user", "content": prompt}])
    return json.loads(raw[raw.find("{"):raw.rfind("}")+1])
def run_chat_task(job_id, req: ChatRequest):
    try:
        reply = call_groq_raw(req.groq_key, req.messages, req.model)
        CHAT_JOBS[job_id] = {"status": "done", "reply": reply}
    except Exception as e:
        CHAT_JOBS[job_id] = {"status": "error", "error": str(e)}

from PIL import Image, ImageDraw

def create_battle_bgm(filename, duration=12):
    sr = 44100
    t = np.linspace(0, duration, int(sr * duration), False)
    pulse = 0.12 * np.sin(2 * np.pi * 55.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t))
    sub = 0.08 * np.sin(2 * np.pi * 82.41 * t)
    bgm = np.int16((pulse + sub) * 28000)
    write_wav(filename, sr, bgm)

def fetch_or_create_scene_image(url, out_path, title_text, color_seed=0, is_battle=False):
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200 and len(r.content) > 2000:
            with open(out_path, "wb") as f:
                f.write(r.content)
            img = Image.open(out_path).convert("RGB").resize((960, 540))
            draw = ImageDraw.Draw(img)
            if is_battle:
                draw.rectangle([6, 6, 954, 534], outline=(251, 191, 36), width=6)
            img.save(out_path, "JPEG")
            return
    except Exception:
        pass
    colors = [(15, 23, 42), (30, 15, 45), (45, 20, 15), (10, 35, 40)]
    bg = colors[color_seed % len(colors)]
    img = Image.new("RGB", (960, 540), color=bg)
    draw = ImageDraw.Draw(img)
    for i in range(0, 960, 35):
        draw.line([(i, 0), (960 - i, 540)], fill=(251, 191, 36), width=2)
    draw.rectangle([20, 20, 940, 520], outline=(56, 189, 248), width=4)
    draw.text((60, 250), title_text[:65], fill=(251, 191, 36))
    img.save(out_path, "JPEG")

async def produce_episode_task(job_id, req: EpisodeRequest):
    temp_files = []
    try:
        bible = load_json(BIBLE_FILE, {"episoden": [], "completed": [], "level": "Level 1 (Menschliches Training & erste Fluch-Funken)", "cliffhanger": "Keiner"})
        past_summary = " | ".join(bible["episoden"][-5:]) if bible["episoden"] else "Erste Folge der Serie."
        JOBS[job_id] = {"status": "running", "step": "1/4: Schreibe Drehbuch & scharfe Anime-Szenen..."}

        prompt = f"""Du bist ein japanischer Top-Anime-Regisseur (Stil: Solo Leveling, Baki & One Piece). Erstelle Staffel {req.season}, Folge {req.episode} zur Idee: "{req.idea}". Hauptfigur: {req.char_name} ({req.char_desc}). Aktueller Stand: {bible.get('level')}. Letzter Cliffhanger: {bible.get('cliffhanger')}. Bisherige Handlung: {past_summary}. Keine Erzähler-Stimme! Nur echte Charakter-Dialoge (hero, villain, ally, master) und Kämpfe mit Cliffhanger. WICHTIG für bild_prompt: Schreibe einen kurzen, klaren englischen Anime-Prompt (max. 15 Wörter, z.B. 'muscular silver-haired anime warrior punching giant rock in dark jungle, crisp cel shading'). Antworte NUR als JSON mit {req.acts} Szenen: {{"titel": "Episodentitel", "zusammenfassung": "1 Satz für Serien-Bibel", "neues_level": "Aktuelles Level nach dieser Folge", "cliffhanger": "Offener Cliffhanger am Ende", "szenen": [{{"nr": 1, "rolle": "hero", "sprecher": "{req.char_name}", "kampf": true, "dialog": "Gesprochener Satz auf Deutsch", "bild_prompt": "Short crisp English anime scene prompt"}}]}}"""
        script = call_groq_json(req.groq_key, prompt)
        clip_files = []
        img_base = "".join(["https://", "image.", "pollinations.", "ai", "/prompt/"])
        sharp_style = "authentic 2d japanese anime tv screenshot, studio A-1 Pictures and Toei Animation cel-shaded art style, hand-drawn bold black ink outlines, flat dramatic anime shading, dynamic action frame, no 3d, no cgi, no photorealism, no airbrush"


        
                JOBS[job_id]["step"] = "2/4: Produziere J-Rock Opening & 3-Schnitt-Trailer..."
        op_inst, op_vox, op_song, op_mp4 = f"output/{job_id}_inst.wav", f"output/{job_id}_vox.mp3", f"output/{job_id}_song.m4a", f"output/{job_id}_op.mp4"
        bgm_wav = f"output/{job_id}_bgm.wav"
        temp_files.extend([op_inst, op_vox, op_song, op_mp4, bgm_wav])
        create_battle_bgm(bgm_wav, duration=15)

        # 1. Schneller 160-BPM J-Rock Instrumental-Beat (9 Sekunden)
        sr = 44100
        t = np.linspace(0, 9, int(sr * 9), False)
        riffs = [146.83, 146.83, 174.61, 196.00, 220.00, 196.00, 174.61, 130.81, 146.83]
        inst = np.zeros_like(t)
        step = sr // 4
        for i in range(0, len(t), step):
            f = riffs[(i // step) % len(riffs)]
            st = t[i:i+step] - t[i]
            guitar = 0.45 * np.tanh(3.5 * np.sin(2 * np.pi * f * st)) + 0.25 * np.sign(np.sin(2 * np.pi * (f * 1.5) * st))
            kick = 0.6 * np.exp(-22 * (st % 0.375)) * np.sin(2 * np.pi * 60 * st)
            snare = 0.3 * np.exp(-30 * ((st + 0.1875) % 0.375)) * np.random.uniform(-1, 1, len(st))
            inst[i:i+step] = (guitar + kick + snare) * np.exp(-0.8 * (st % 0.375))
        write_wav(op_inst, sr, np.int16(inst / np.max(np.abs(inst)) * 28000))

        # 2. Japanischer Anime-Opening-Refrain (Gesang/Shouting via edge-tts)
        jp_lyrics = call_groq_raw(req.groq_key, [{"role": "user", "content": f"Schreibe einen extrem kurzen, epischen japanischen Shonen-Anime-Opening-Refrain (maximal 12 japanische Wörter in Hiragana/Katakana, keine Übersetzung) für den Helden {req.char_name} und seine goldene Blitz-Aura."}])
        await edge_tts.Communicate(jp_lyrics.strip()[:80], "ja-JP-KeitaNeural", pitch="+6Hz", rate="+18%").save(op_vox)
        subprocess.run(["ffmpeg", "-y", "-threads", "1", "-i", op_inst, "-i", op_vox, "-filter_complex", "[0:a]volume=0.85[m];[1:a]volume=1.5[v];[m][v]amix=inputs=2:duration=first[a]", "-map", "[a]", "-c:a", "aac", "-ar", "44100", "-ac", "2", op_song], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 3. Drei schnelle Trailer-Schnitte (je 3 Sekunden = 9 Sekunden Opening)
        op_cuts_prompts = [
            f"{sharp_style}, lone muscular warrior silhouette standing on cliff in dark jungle wind, dramatic sky",
            f"{sharp_style}, glowing menacing eyes in dark forest shadows, intense anime rivalry tension",
            f"{sharp_style}, roaring silverback ape-warrior unleashing golden lightning aura punch, epic climax frame"
        ]
        op_cut_files = []
        for c_idx, c_prompt in enumerate(op_cuts_prompts):
            c_img, c_vid = f"output/{job_id}_opc{c_idx}.jpg", f"output/{job_id}_opc{c_idx}.mp4"
            temp_files.extend([c_img, c_vid])
            c_url = img_base + requests.utils.quote(c_prompt) + f"?width=960&height=540&model=flux&seed={770+c_idx}&nologo=true"
            fetch_or_create_scene_image(c_url, c_img, f"GŌKI-EN • S0{req.season}E0{req.episode}", c_idx, is_battle=(c_idx == 2))
            zoom_expr = "scale=1020:574,crop=960:540:'30+22*sin(t*14)':'17+12*cos(t*11)'" if c_idx == 2 else "scale=1000:562,crop=960:540:'20+12*sin(t*2)':11"
            subprocess.run(["ffmpeg", "-y", "-threads", "1", "-loop", "1", "-i", c_img, "-vf", zoom_expr, "-c:v", "libx264", "-preset", "ultrafast", "-t", "3", "-pix_fmt", "yuv420p", "-an", c_vid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            op_cut_files.append(c_vid)

        op_list = f"output/{job_id}_oplist.txt"
        temp_files.append(op_list)
        with open(op_list, "w") as f:
            for oc in op_cut_files:
                f.write(f"file '{os.path.abspath(oc)}'\n")
        subprocess.run(["ffmpeg", "-y", "-threads", "1", "-f", "concat", "-safe", "0", "-i", op_list, "-i", op_song, "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest", op_mp4], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clip_files.append(op_mp4)


        for idx, s in enumerate(script["szenen"]):
            JOBS[job_id]["step"] = f"3/4: Rendere Szene {idx+1}/{len(script['szenen'])} ({s['sprecher']})..."
            img_path, voice_path, mix_path, vid_path = f"output/{job_id}_s{idx}.jpg", f"output/{job_id}_v{idx}.mp3", f"output/{job_id}_m{idx}.mp3", f"output/{job_id}_s{idx}.mp4"
            temp_files.extend([img_path, voice_path, mix_path, vid_path])
            is_battle = bool(s.get("kampf", True))
            full_p = f"{sharp_style}, {s['bild_prompt']}"
            img_u = img_base + requests.utils.quote(full_p) + f"?width=960&height=540&model=flux&seed={1000+idx}&nologo=true"
            fetch_or_create_scene_image(img_u, img_path, f"Szene {idx+1}: {s['sprecher']}", idx + 1, is_battle=is_battle)
            await generate_voice_line(s["dialog"], s.get("rolle", "hero"), voice_path)

            subprocess.run(["ffmpeg", "-y", "-threads", "1", "-i", voice_path, "-i", bgm_wav, "-filter_complex", "[0:a]volume=1.4[v];[1:a]volume=0.28[b];[v][b]amix=inputs=2:duration=first[a]", "-map", "[a]", "-ar", "44100", "-ac", "2", mix_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            vf_shake = "scale=1000:562,crop=960:540:'20+18*sin(t*12)':'11+10*cos(t*9)'" if is_battle else "scale=980:551,crop=960:540:'10+6*sin(t*1.5)':5"
            subprocess.run(["ffmpeg", "-y", "-threads", "1", "-loop", "1", "-i", img_path, "-i", mix_path, "-vf", vf_shake, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest", vid_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            clip_files.append(vid_path)

        JOBS[job_id]["step"] = "4/4: Schneide fertige MP4-Episode..."
        list_txt, final_mp4 = f"output/{job_id}_list.txt", f"output/{job_id}_FINAL.mp4"
        temp_files.append(list_txt)
        with open(list_txt, "w") as f:
            for c in clip_files:
                f.write(f"file '{os.path.abspath(c)}'\n")
        subprocess.run(["ffmpeg", "-y", "-threads", "1", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", final_mp4], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        for tf in temp_files:
            if os.path.exists(tf):
                os.remove(tf)

        ep_summary = f"S0{req.season}E0{req.episode} ({script['titel']}): {script['zusammenfassung']}"
        bible["episoden"].append(ep_summary)
        bible["level"] = script.get("neues_level", bible.get("level"))
        bible["cliffhanger"] = script.get("cliffhanger", "Offen")
        bible.setdefault("completed", []).append({
            "season": req.season, "episode": req.episode,
            "titel": script["titel"], "video_file": f"{job_id}_FINAL.mp4",
            "script": script, "timestamp": time.strftime("%d.%m. %H:%M")
        })
        save_json(BIBLE_FILE, bible)
        JOBS[job_id] = {"status": "done", "video_file": f"{job_id}_FINAL.mp4", "script": script}
    except Exception as e:
        JOBS[job_id] = {"status": "error", "error": str(e)}



async def night_autopilot_loop(req: NightAutopilotRequest):
    global NIGHT_RUNNING
    NIGHT_RUNNING = True
    try:
        for i in range(req.max_episodes):
            if not NIGHT_RUNNING:
                break
            bible = load_json(BIBLE_FILE, {"episoden": [], "completed": [], "level": "Level 1", "cliffhanger": "Keiner"})
            next_ep_num = len(bible.get("completed", [])) + 1
            season = ((next_ep_num - 1) // 10) + 1
            episode = ((next_ep_num - 1) % 10) + 1
            past = " | ".join(bible["episoden"][-5:]) if bible["episoden"] else "Start der Serie."

            save_json(NIGHT_STATE_FILE, {"running": True, "current": f"Plane S0{season}E0{episode}..."})
            idea_prompt = f"Erfinde eine extrem spannende 2-Satz-Handlung für Staffel {season}, Folge {episode} des Animes von {req.char_name} ({req.char_desc}). Aktuelles Level: {bible.get('level')}. Letzter Cliffhanger: {bible.get('cliffhanger')}. Bisher passiert: {past}. Löse den Cliffhanger auf und baue einen neuen Solo-Leveling-Spannungsbogen ein!"
            next_idea = call_groq_raw(req.groq_key, [{"role": "user", "content": idea_prompt}])

            save_json(NIGHT_STATE_FILE, {"running": True, "current": f"Rendere S0{season}E0{episode}..."})
            job_id = f"auto_{uuid.uuid4().hex[:6]}"
            ep_req = EpisodeRequest(
                groq_key=req.groq_key, season=season, episode=episode,
                idea=next_idea, char_name=req.char_name, char_desc=req.char_desc, style=req.style, acts=4
            )
            await produce_episode_task(job_id, ep_req)
            await asyncio.sleep(5)
    finally:
        NIGHT_RUNNING = False
        save_json(NIGHT_STATE_FILE, {"running": False, "current": "Nacht-Produktion abgeschlossen."})
BRAIN_FILE = "autonomous_brain.json"
BRAIN_RUNNING = False

class BrainRequest(BaseModel):
    groq_key: str
    topic: str

async def autonomous_brain_loop(req: BrainRequest):
    global BRAIN_RUNNING
    BRAIN_RUNNING = True
    try:
        while BRAIN_RUNNING:
            brain = load_json(BRAIN_FILE, {"wissen": [], "code_upgrades": []})
            recent_knowledge = " | ".join(brain["wissen"][-8:]) if brain["wissen"] else "Start."

            # 1. Selbstständiges Lernen & Weltbau für Gōki-En
            learn_prompt = f"""Du bist eine autonom lernende Anime-Regie-KI. Auftrag: "{req.topic}". Bisheriges Wissen: {recent_knowledge}.
Erarbeite JETZT einen tiefgehenden neuen Wissensbaustein (Kampftechnik, Gegner-Design, Weltregel oder Spannungsbogen für Gōki-En) UND entwirf einen konkreten Python/HTML-Code-Vorschlag, um unser NOVA-Studio noch besser zu machen.
Antworte NUR als JSON: {{"thema": "Kurzer Titel", "wissen": "Detaillierter Lerninhalt (2-3 Sätze)", "code_idee": "Kurzer Titel des Code-Upgrades", "code_snippet": "Sauberer, kopierbarer Python- oder JS-Code"}}"""

            try:
                data = call_groq_json(req.groq_key, learn_prompt)
                entry = f"[{data.get('thema', 'Wissen')}]: {data.get('wissen', '')}"
                brain["wissen"].append(entry)
                if data.get("code_snippet"):
                    brain["code_upgrades"].append({
                        "titel": data.get("code_idee", "Auto-Optimierung"),
                        "code": data.get("code_snippet"),
                        "zeit": time.strftime("%d.%m. %H:%M")
                    })
                save_json(BRAIN_FILE, brain)
            except Exception:
                pass

            # Alle 45 Sekunden neuer Lernschritt (hält auch den Render-Server wach!)
            for _ in range(45):
                if not BRAIN_RUNNING:
                    break
                await asyncio.sleep(1)
    finally:
        BRAIN_RUNNING = False

@app.post("/brain/start")
async def start_brain(req: BrainRequest, bg: BackgroundTasks):
    if BRAIN_RUNNING:
        return {"status": "already_running"}
    bg.add_task(autonomous_brain_loop, req)
    return {"status": "started"}

@app.post("/brain/stop")
def stop_brain():
    global BRAIN_RUNNING
    BRAIN_RUNNING = False
    return {"status": "stopped"}

@app.get("/brain/sync")
def sync_brain():
    brain = load_json(BRAIN_FILE, {"wissen": [], "code_upgrades": []})
    return {"running": BRAIN_RUNNING, "wissen": brain["wissen"][-20:], "code_upgrades": brain["code_upgrades"][-10:]}

@app.get("/")
def health():
    return {"status": "NOVA ENGINE 24/7 ONLINE", "night_running": NIGHT_RUNNING}

@app.post("/chat_async")
def start_chat_job(req: ChatRequest, bg: BackgroundTasks):
    job_id = uuid.uuid4().hex[:8]
    CHAT_JOBS[job_id] = {"status": "running"}
    bg.add_task(run_chat_task, job_id, req)
    return {"job_id": job_id}

@app.get("/chat_status/{job_id}")
def get_chat_status(job_id: str):
    return CHAT_JOBS.get(job_id, {"status": "not_found"})

@app.post("/produce")
async def start_job(req: EpisodeRequest, bg: BackgroundTasks):
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "running", "step": "Initialisiere Server..."}
    bg.add_task(produce_episode_task, job_id, req)
    return {"job_id": job_id}

@app.get("/status/{job_id}")
def get_status(job_id: str):
    return JOBS.get(job_id, {"status": "not_found"})

@app.post("/night/start")
async def start_night(req: NightAutopilotRequest, bg: BackgroundTasks):
    if NIGHT_RUNNING:
        return {"status": "already_running"}
    bg.add_task(night_autopilot_loop, req)
    return {"status": "started"}

@app.post("/night/stop")
def stop_night():
    global NIGHT_RUNNING
    NIGHT_RUNNING = False
    return {"status": "stopping"}

@app.get("/night/episodes")
def get_night_episodes():
    bible = load_json(BIBLE_FILE, {"episoden": [], "completed": []})
    state = load_json(NIGHT_STATE_FILE, {"running": NIGHT_RUNNING, "current": "Bereit"})
    return {"state": state, "episodes": bible.get("completed", [])}
