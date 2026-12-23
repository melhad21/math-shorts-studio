import time
import os
import sys
import re
import json
import wave
import base64
import shutil
import asyncio
import subprocess
import requests
import numpy as np

API_KEY = os.environ["GEMINI_API_KEY"]
TOPIC = os.environ.get("VIDEO_TOPIC", "Why e^(i*pi) + 1 = 0")
FEEDBACK = os.environ.get("USER_FEEDBACK", "")
MODE = os.environ.get("RENDER_MODE", "preview").strip().lower()

STYLE_MEMORY = ""
if os.path.exists("build/last_approved_scene.py"):
    with open("build/last_approved_scene.py", encoding="utf-8") as f:
        STYLE_MEMORY = f.read()[:2500]

MASTER_PROMPT = (
    "You are an elite Mathematical Visual Director & Viral YouTube Shorts Architect "
    "(3Blue1Brown + Modern Kinetic Motion style).\n"
    "GOLDEN RULE: ONLY take inspiration from viral dark-background math animations and past approved style. "
    "NEVER copy or duplicate any existing video.\n"
    "Create a 2 to 2.5 minute (125-155s) English visual math video with:\n"
    "1. 0-2s immediate visual motion hook + curiosity paradox (zero blank frames).\n"
    "2. Visual-first proof (moving dots, rotating vectors, morphing shapes, glowing waves).\n"
    "3. 2-3s dynamic pacing with glowing neon accents (#00F5D4, #FEE440, #F15BB5, #9B5DE5) "
    "on deep dark canvas (self.camera.background_color = '#090A0F').\n"
    "4. Seamless loop ending back to the opening hook.\n"
    "5. Configure 9:16 portrait (config.frame_width = 9, config.frame_height = 16) and keep ALL objects "
    "strictly inside x in [-3.5, 3.5] and y in [-4.2, 6.0] so they never overlap bottom subtitles.\n"
    f"PAST APPROVED STYLE:\n{STYLE_MEMORY if STYLE_MEMORY else 'First video - set the gold standard!'}\n"
    "Return STRICT JSON ONLY with keys:\n"
    "- 'narration': 75-110 words punchy English voiceover (no stage directions).\n"
    "- 'manim_code': complete runnable Manim Community Edition code starting with `from manim import *` "
    "and defining `class MathShort(Scene):`.\n"
    f"MINIMUM 2 MINUTES RULE: Build a rich multi-chapter visual explanation (Hook -> Intuition -> Step-by-Step Visual Proof -> Edge Case -> Summary & Loop). Total narration MUST be 320-420 words and total Manim run_time MUST be 125-155 seconds. NEVER fade everything out to a blank black screen at the end.\nTOPIC: {TOPIC}\n"
    f"FEEDBACK: {FEEDBACK if FEEDBACK else 'None (First draft)'}\n"
)

def parse_safe_json(raw_text: str) -> dict:
    raw = raw_text.strip()
    start_idx = raw.find("{")
    end_idx = raw.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError("No JSON object found in model output.")
    raw = raw[start_idx:end_idx + 1]

    # Direct parse first
    try:
        return json.loads(raw, strict=False)
    except json.JSONDecodeError:
        pass

    # Repair unescaped backslashes (common in LaTeX strings)
    clean_chars = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in ['"', "\\", "/", "b", "f", "n", "r", "t"]:
                clean_chars.append(ch)
                clean_chars.append(nxt)
                i += 2
                continue
            if nxt == "u" and i + 5 < n and all(c in "0123456789abcdefABCDEF" for c in raw[i + 2:i + 6]):
                clean_chars.append(raw[i:i + 6])
                i += 6
                continue
            clean_chars.append("\\\\")
            clean_chars.append(nxt)
            i += 2
            continue
        clean_chars.append(ch)
        i += 1
    return json.loads("".join(clean_chars), strict=False)

def call_gemini_json(prompt, required_keys=("manim_code",)):
    models = ["gemini-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-carbon", "gemini-4-neon"]
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7}
    }
    last_err = ""
    for round_idx in range(3):
        for m in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={API_KEY}"
            try:
                r = requests.post(url, json=payload, timeout=120)
                if r.status_code != 200:
                    last_err = f"{m} -> {r.status_code}: {r.text[:200]}"
                    print(f"Model skipped (round {round_idx+1}/3): {last_err}", flush=True)
                    if r.status_code in (500, 502, 503, 504):
                        time.sleep(5 + round_idx * 5)
                    continue
                print(f"Using model: {m}", flush=True)
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = parse_safe_json(txt)
                if not all(k in parsed and str(parsed[k]).strip() for k in required_keys):
                    raise ValueError(f"Missing required keys: {required_keys}")
                return parsed
            except Exception as e:
                last_err = f"{m} -> {e}"
                print(f"Model failed (round {round_idx+1}/3): {last_err}", flush=True)
    raise RuntimeError(f"Gemini API failed: {last_err}")


def generate_voiceover(text: str, out_wav: str = "build/voice.wav") -> str:
    tts_models = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-2.5-flash-preview-tts"]
    for m in tts_models:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={API_KEY}"
            r = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": text}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}},
                    },
                },
                timeout=120,
            )
            if r.status_code == 200:
                pcm = base64.b64decode(r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
                if not pcm:
                    raise ValueError("Empty PCM audio")
                with wave.open(out_wav, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(24000)
                    wf.writeframes(pcm)
                print(f"Voice generated via {m} (Locked Voice: Puck)")
                return out_wav
        except Exception as e:
            print(f"TTS {m} skipped: {e}")

    import edge_tts
    asyncio.run(edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+5%").save("build/voice.mp3"))
    subprocess.run(["ffmpeg", "-y", "-i", "build/voice.mp3", "-ar", "44100", "-ac", "1", out_wav], check=True)
    return out_wav

def generate_sfx_and_bgm(duration_sec: float, out_wav: str = "build/bgm_sfx.wav") -> str:
    sr = 44100
    duration_sec = max(1.0, float(duration_sec))
    n_samples = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)

    bgm = (
        0.18 * np.sin(2 * np.pi * 110.0 * t)
        + 0.12 * np.sin(2 * np.pi * 164.81 * t)
        + 0.10 * np.sin(2 * np.pi * 220.0 * t)
        + 0.06 * np.sin(2 * np.pi * 261.63 * t)
    ) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.25 * t))

    sfx = np.zeros_like(t)
    w_len = min(int(0.6 * sr), len(sfx))
    wt = np.linspace(0, w_len / sr, w_len)
    sfx[:w_len] += np.random.normal(0, 1, w_len) * np.sin(np.pi * wt / max(wt[-1], 0.01)) ** 2 * 0.35

    for beat in np.arange(3.0, max(3.5, duration_sec - 1.5), 4.5):
        idx = int(beat * sr)
        p_len = int(0.18 * sr)
        if idx + p_len < len(sfx):
            pt = np.linspace(0, 0.18, p_len)
            sfx[idx:idx + p_len] += np.sin(2 * np.pi * (600 + 800 * np.exp(-pt * 25)) * pt) * np.exp(-pt * 22) * 0.45

    mix = np.clip(bgm * 0.35 + sfx * 0.7, -0.95, 0.95)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((mix * 32767).astype(np.int16).tobytes())
    return out_wav

def fmt_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def generate_pro_captions(audio_path: str, ass_path: str = "build/captions.ass") -> str:
    from faster_whisper import WhisperModel
    segments, _ = WhisperModel("base.en", device="cpu", compute_type="int8").transcribe(
        audio_path, word_timestamps=True
    )
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: ViralPro,Montserrat ExtraBold,88,&H00FFFFFF,&H0040E4FE,&H00000000,&H99000000,-1,0,0,0,100,100,2,0,1,9,4,2,60,60,360,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    words = [w for seg in segments if seg.words for w in seg.words]
    lines = [header]
    for i in range(0, len(words), 3):
        chunk = words[i:i + 3]
        for idx, aw in enumerate(chunk):
            styled = []
            for j, w in enumerate(chunk):
                txt = re.sub(r"[\\{}]", "", w.word.strip().upper())
                if not txt:
                    continue
                if j == idx:
                    styled.append(
                        "{\\c&H0040E4FE&\\fscx100\\fscy100\\t(0,70,\\fscx116\\fscy116)}"
                        + txt
                        + "{\\c&H00FFFFFF&\\fscx100\\fscy100}"
                    )
                else:
                    styled.append(txt)
            if not styled:
                continue
            st = max(0.0, float(aw.start))
            en = max(st + 0.06, float(aw.end))
            lines.append(f"Dialogue: 0,{fmt_ass_time(st)},{fmt_ass_time(en)},ViralPro,,0,0,0,,{' '.join(styled)}\n")
    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return ass_path

def get_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ]).decode().strip()
    return float(out)

def find_rendered_mp4() -> str:
    for root, _, files in os.walk("media"):
        if "manim_raw.mp4" in files:
            return os.path.join(root, "manim_raw.mp4")
    raise FileNotFoundError("manim_raw.mp4 not found after Manim render.")

def main():
    os.makedirs("build", exist_ok=True)
    reused_voice = False

    if MODE == "final" and os.path.exists("build/pending_scene.py") and os.path.exists("build/pending_narration.txt"):
        print("Reusing approved preview scene & narration for 1080p60 final render...")
        shutil.copyfile("build/pending_scene.py", "build/scene.py")
        shutil.copyfile("build/pending_narration.txt", "build/narration.txt")
        with open("build/narration.txt", encoding="utf-8") as f:
            narration = f.read().strip()
        if os.path.exists("build/pending_voice.wav") and os.path.getsize("build/pending_voice.wav") > 1000:
            shutil.copyfile("build/pending_voice.wav", "build/voice.wav")
            reused_voice = True
    else:
        data = call_gemini_json(MASTER_PROMPT, required_keys=("narration", "manim_code"))
        with open("build/scene.py", "w", encoding="utf-8") as f:
            f.write(data["manim_code"])
        narration = data["narration"].strip()
        with open("build/narration.txt", "w", encoding="utf-8") as f:
            f.write(narration)

    q = ["-ql", "-r", "540,960", "--fps", "24"] if MODE == "preview" else ["-qh", "-r", "1080,1920", "--fps", "60"]
    for attempt in range(3):
        shutil.rmtree("media", ignore_errors=True)
        res = subprocess.run(
            ["manim"] + q + ["build/scene.py", "MathShort", "-o", "manim_raw.mp4"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            break
        print(f"Auto-fixing Manim error (attempt {attempt + 1})...")
        print(res.stderr[-800:])
        with open("build/scene.py", encoding="utf-8") as f:
            old_code = f.read()
        fixed = call_gemini_json(
            f"Fix this Manim Python error, return ONLY JSON with key 'manim_code':\n{res.stderr[-1500:]}\nCODE:\n{old_code}",
            required_keys=("manim_code",),
        )
        with open("build/scene.py", "w", encoding="utf-8") as f:
            f.write(fixed["manim_code"])
    else:
        sys.exit("Manim failed after 3 auto-fix attempts.")

    mp4 = find_rendered_mp4()
    wav = "build/voice.wav" if reused_voice else generate_voiceover(narration)
    dur_vo = get_duration(wav)
    dur_mp4 = get_duration(mp4)
    out_dur = max(dur_vo, dur_mp4) + 0.4

    bgm_sfx = generate_sfx_and_bgm(out_dur + 0.5)
    ass = generate_pro_captions(wav)

    out = "build/preview.mp4" if MODE == "preview" else "build/final_short.mp4"
    crf = "28" if MODE == "preview" else "17"
    subprocess.run([
        "ffmpeg", "-y", "-i", mp4, "-i", wav, "-i", bgm_sfx,
        "-filter_complex",
        f"[0:v]tpad=stop_mode=clone:stop_duration=30,vignette=PI/6,eq=contrast=1.05:saturation=1.15,ass={ass}[v];"
        f"[1:a]aresample=44100,volume=1.3,apad=pad_dur=30,asplit=2[vo_sc][vo_mix];"
        f"[2:a][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
        f"[vo_mix][ducked]amix=inputs=2:duration=shortest:normalize=0[a]",
        "-map", "[v]", "-map", "[a]",
        "-t", f"{out_dur:.2f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", crf, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", out,
    ], check=True)
    print(f"MASTERED SUCCESSFULLY: {out}")

if __name__ == "__main__":
    main()
