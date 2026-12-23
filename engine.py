import os, sys, json, wave, subprocess, requests, asyncio
import numpy as np

API_KEY = os.environ["GEMINI_API_KEY"]
TOPIC = os.environ.get("VIDEO_TOPIC", "Why e^(i*pi) + 1 = 0")
FEEDBACK = os.environ.get("USER_FEEDBACK", "")
MODE = os.environ.get("RENDER_MODE", "preview")

# قراءة آخر كود ناجح من الأرشيف باش يبقى يتعلم ويحافظ على نفس الستايل
STYLE_MEMORY = ""
if os.path.exists("build/last_approved_scene.py"):
    STYLE_MEMORY = open("build/last_approved_scene.py", encoding="utf-8").read()[:2500]

MASTER_PROMPT = f"""
You are an elite Mathematical Visual Director & Viral YouTube Shorts Architect (3Blue1Brown + Modern Kinetic Motion style).

### GOLDEN RULE — STRICT ORIGINALITY:
- ONLY take inspiration from viral dark-background math animations and our past approved style.
- NEVER copy or duplicate any existing video. Every explanation and visual sequence must be 100% original.

### VIRAL RETENTION & VISUAL QUALITY STANDARDS (ENGLISH SHORTS, 30-45 SECONDS):
1. **0-2s Visual Hook:** Immediate motion on frame 1 (zero blank frames!) + a mind-bending question or paradox.
2. **Visual-First Proof:** Show WHY the math works visually (moving dots, rotating vectors, morphing shapes, glowing waves).
3. **2-3s Dopamine Pacing:** Never let the screen stay static. Use smooth transitions (`rate_func=smooth`), glowing neon accents (#00F5D4 cyan, #FEE440 yellow, #F15BB5 magenta, #9B5DE5 purple) on deep dark canvas (`self.camera.background_color = "#090A0F"`).
4. **Seamless Loop:** End narration so it loops cleanly back to the opening hook.

### PAST APPROVED STYLE REFERENCE (LEARN PACING & COLORS FROM THIS, DO NOT COPY TOPIC):
{STYLE_MEMORY if STYLE_MEMORY else "First video — set the gold standard!"}

### OUTPUT FORMAT (STRICT JSON ONLY, NO MARKDOWN):
Return valid JSON with exactly two keys:
- "narration": Punchy English voiceover (75-110 words, short crisp sentences, no stage directions).
- "manim_code": Complete runnable Manim Community Edition code (`from manim import *`) defining `class MathShort(Scene):` configured for 9:16 portrait (`config.frame_width = 9`, `config.frame_height = 16`, keep all objects safely inside x in [-3.5, 3.5] and y in [-3.5, 5.5] so they NEVER touch the bottom subtitles).

TOPIC: {TOPIC}
USER FEEDBACK TO APPLY: {FEEDBACK if FEEDBACK else "None (First draft)"}
"""

def call_gemini_json(prompt):
    models = ["gemini-4-carbon", "gemini-4-neon", "gemini-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7}}
    last_err = ""
    for m in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={API_KEY}"
        r = requests.post(url, json=payload, timeout=120)
        if r.status_code == 200:
            print(f"Using model: {m}")
            raw = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            import re
            try:
                return json.loads(raw, strict=False)
            except Exception:
                fixed_raw = re.sub(r"\\(?!["\\/bfnrtu])", r"\\\\", raw)
                return json.loads(fixed_raw, strict=False)
        last_err = f"{m} -> {r.status_code}: {r.text[:200]}"
    raise RuntimeError(f"Gemini API failed: {last_err}")

def generate_voiceover(text, out_wav="build/voice.wav"):
    tts_models = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-2.5-flash-preview-tts"]
    for m in tts_models:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={API_KEY}"
            r = requests.post(url, json={
                "contents": [{"parts": [{"text": f"Speak in a consistent, confident, clear, fast-paced viral science narrator voice: {text}"}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}}
                }
            }, timeout=120)
            if r.status_code == 200:
                import base64
                pcm = base64.b64decode(r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
                with wave.open(out_wav, "wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000); wf.writeframes(pcm)
                print(f"Voice generated via {m} (Locked Voice: Puck)")
                return out_wav
        except Exception as e:
            print(f"TTS {m} skipped: {e}")
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+5%").save("build/voice.mp3"))
    subprocess.run(["ffmpeg", "-y", "-i", "build/voice.mp3", "-ar", "44100", "-ac", "1", out_wav], check=True)
    return out_wav

def generate_sfx_and_bgm(duration_sec, out_wav="build/bgm_sfx.wav"):
    sr = 44100
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    bgm = (
        0.18 * np.sin(2 * np.pi * 110.0 * t) +
        0.12 * np.sin(2 * np.pi * 164.81 * t) +
        0.10 * np.sin(2 * np.pi * 220.0 * t) +
        0.06 * np.sin(2 * np.pi * 261.63 * t)
    ) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.25 * t))

    sfx = np.zeros_like(t)
    w_len = int(0.6 * sr)
    wt = np.linspace(0, 0.6, w_len)
    sfx[:w_len] += np.random.normal(0, 1, w_len) * np.sin(np.pi * wt / 0.6) ** 2 * 0.35

    for beat in np.arange(3.0, max(3.5, duration_sec - 1.5), 4.5):
        idx = int(beat * sr)
        p_len = int(0.18 * sr)
        if idx + p_len < len(sfx):
            pt = np.linspace(0, 0.18, p_len)
            sfx[idx:idx+p_len] += np.sin(2 * np.pi * (600 + 800 * np.exp(-pt * 25)) * pt) * np.exp(-pt * 22) * 0.45

    mix = np.clip((bgm * 0.35 + sfx * 0.7), -0.95, 0.95)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes((mix * 32767).astype(np.int16).tobytes())
    return out_wav

def generate_pro_captions(audio_path, ass_path="build/captions.ass"):
    from faster_whisper import WhisperModel
    segments, _ = WhisperModel("base.en", device="cpu", compute_type="int8").transcribe(audio_path, word_timestamps=True)

    # PRO VIRAL SHORTS SUBTITLES: Montserrat ExtraBold, Thick Crisp Outline, Soft Shadow, Pop-in Active Word
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ViralPro,Montserrat ExtraBold,88,&H00FFFFFF,&H0040E4FE,&H00000000,&H99000000,-1,0,0,0,100,100,2,0,1,9,4,2,60,60,360,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    fmt = lambda t: f"{int(t//3600)}:{int((t%3600)//60):02d}:{int(t%60):02d}.{int((t%1)*100):02d}"
    words = [w for seg in segments if seg.words for w in seg.words]
    lines = [header]
    for i in range(0, len(words), 3):
        chunk = words[i:i+3]
        for idx, aw in enumerate(chunk):
            styled = []
            for j, w in enumerate(chunk):
                txt = w.word.strip().upper()
                if j == idx:
                    styled.append(r"{\c&H0040E4FE&\fscx100\fscy100\t(0,70,\fscx116\fscy116)}" + txt + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    styled.append(txt)
            lines.append(f"Dialogue: 0,{fmt(aw.start)},{fmt(aw.end)},ViralPro,,0,0,0,,{' '.join(styled)}\n")
    open(ass_path, "w", encoding="utf-8").writelines(lines)
    return ass_path

def get_duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path]).decode().strip())

def main():
    os.makedirs("build", exist_ok=True)
    data = call_gemini_json(MASTER_PROMPT)
    open("build/scene.py", "w", encoding="utf-8").write(data["manim_code"])
    open("build/narration.txt", "w", encoding="utf-8").write(data["narration"])

    q = ["-ql", "-r", "540,960", "--fps", "24"] if MODE == "preview" else ["-qh", "-r", "1080,1920", "--fps", "60"]
    for attempt in range(3):
        res = subprocess.run(["manim"] + q + ["build/scene.py", "MathShort", "-o", "manim_raw.mp4"], capture_output=True, text=True)
        if res.returncode == 0: break
        print(f"Auto-fixing Manim error (attempt {attempt+1})...")
        fixed = call_gemini_json(f"Fix this Manim Python error, return ONLY JSON with key 'manim_code':\n{res.stderr[-1500:]}\nCODE:\n{open('build/scene.py').read()}")
        open("build/scene.py", "w", encoding="utf-8").write(fixed["manim_code"])
    else:
        sys.exit("Manim failed after 3 auto-fix attempts.")

    mp4 = subprocess.check_output("find media -name 'manim_raw.mp4' | head -n 1", shell=True).decode().strip()
    wav = generate_voiceover(data["narration"])
    dur = max(get_duration(wav), get_duration(mp4)) + 0.5
    bgm_sfx = generate_sfx_and_bgm(dur)
    ass = generate_pro_captions(wav)

    out = "build/preview.mp4" if MODE == "preview" else "build/final_short.mp4"
    crf = "28" if MODE == "preview" else "17"
    subprocess.run([
        "ffmpeg", "-y", "-i", mp4, "-i", wav, "-i", bgm_sfx,
        "-filter_complex",
        f"[0:v]vignette=PI/6,eq=contrast=1.05:saturation=1.15,ass={ass}[v];"
        f"[1:a]aresample=44100,volume=1.3[vo];"
        f"[2:a][vo]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
        f"[vo][ducked]amix=inputs=2:duration=shortest:normalize=0[a]",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "fast", "-crf", crf, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", out
    ], check=True)
    print(f"MASTERED SUCCESSFULLY: {out}")

if __name__ == "__main__":
    main()
