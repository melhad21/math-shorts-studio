import threading
API_LOCK = threading.Lock()
import os
import sys
import re
import time
import json
import wave
import base64
import shutil
import asyncio
import subprocess
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

API_KEY = os.environ["GEMINI_API_KEY"]
FREEAI_KEY = os.environ.get("FREEAI_API_KEY", "").strip()
TOPIC = os.environ.get("VIDEO_TOPIC", "Evaluate the integral of (x^2 + 2x + 5)/(x + 1) from 0 to 4")
FEEDBACK = os.environ.get("USER_FEEDBACK", "")
MODE = os.environ.get("RENDER_MODE", "preview").strip().lower()
AUDIO_MODE = os.environ.get("AUDIO_MODE", "voice").strip().lower()

STYLE_MEMORY = ""
if os.path.exists("build/last_approved_scene.py"):
    with open("build/last_approved_scene.py", encoding="utf-8") as f:
        STYLE_MEMORY = f.read()[:2500]

REFERENCES_TEXT = ""
if os.path.exists("build/references.txt"):
    with open("build/references.txt", encoding="utf-8") as f:
        REFERENCES_TEXT = f.read()[:2000]


def parse_safe_json(raw_text: str) -> dict:
    raw = raw_text.strip()
    start_idx = raw.find("{")
    end_idx = raw.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError("No JSON object found in model output.")
    raw = raw[start_idx:end_idx + 1]
    try:
        return json.loads(raw, strict=False)
    except json.JSONDecodeError:
        pass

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


def extract_text_from_parts(parts: list) -> str:
    texts = [p.get("text", "") for p in parts if not p.get("thought") and "text" in p]
    if not texts:
        texts = [p.get("text", "") for p in parts if "text" in p]
    return "\n".join(texts).strip()


def call_freeai_json(prompt, required_keys=("manim_code",)):
    if not FREEAI_KEY:
        return None
    url = "https://www.freeai.com/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {FREEAI_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "auto/coding:free",
        "messages": [
            {"role": "system", "content": "Return ONLY valid raw JSON. No markdown fences, no extra text."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.6
    }
    for attempt in range(3):
        try:
            with API_LOCK:
                time.sleep(2)
                r = requests.post(url, headers=headers, json=payload, timeout=240)
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"]
                parsed = parse_safe_json(txt)
                if all(k in parsed and str(parsed[k]).strip() for k in required_keys):
                    print("Using provider: FreeAI (auto/coding:free)", flush=True)
                    return parsed
            else:
                print(f"FreeAI skipped ({r.status_code}): {r.text[:180]}", flush=True)
                time.sleep(5)
        except Exception as e:
            print(f"FreeAI attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(4)
    return None

def call_gemini_json(prompt: str, required_keys=("manim_code",), thinking_budget: int = 24576) -> dict:
    models = ["gemini-helium", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    last_err = ""
    for round_idx in range(5):
        for m in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={API_KEY}"
            configs = [
                {"responseMimeType": "application/json", "temperature": 0.65, "thinkingConfig": {"thinkingBudget": thinking_budget}},
                {"responseMimeType": "application/json", "temperature": 0.65},
            ]
            for cfg in configs:
                payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}
                try:
                    with API_LOCK:
                        time.sleep(4)
                        r = requests.post(url, json=payload, timeout=240)
                    if r.status_code == 400 and "thinkingConfig" in cfg:
                        continue
                    if r.status_code != 200:
                        last_err = f"{m} -> {r.status_code}: {r.text[:200]}"
                        print(f"Model skipped: {last_err}", flush=True)
                        if r.status_code in (429, 500, 502, 503, 504):
                            time.sleep(15 + round_idx * 10)
                        break
                    mode_lbl = "MAX THINKING" if "thinkingConfig" in cfg else "STANDARD"
                    print(f"Using model: {m} ({mode_lbl})", flush=True)
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    parsed = parse_safe_json(extract_text_from_parts(parts))
                    if not all(k in parsed for k in required_keys):
                        raise ValueError(f"Missing required keys: {required_keys}")
                    return parsed
                except Exception as e:
                    last_err = f"{m} -> {e}"
                    print(f"Model failed: {last_err}", flush=True)
                    break
    raise RuntimeError(f"Gemini API failed: {last_err}")


def generate_voiceover(text: str, out_wav: str) -> str:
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
                    raise ValueError("Empty PCM")
                with wave.open(out_wav, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(24000)
                    wf.writeframes(pcm)
                return out_wav
        except Exception as e:
            print(f"TTS {m} skipped: {e}", flush=True)

    import edge_tts
    tmp_mp3 = out_wav + ".mp3"
    asyncio.run(edge_tts.Communicate(text, "en-US-AndrewNeural", rate="+4%").save(tmp_mp3))
    subprocess.run(["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "24000", "-ac", "1", out_wav], check=True)
    return out_wav


def get_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ]).decode().strip()
    return float(out)


def generate_cinematic_bgm_and_sfx(total_dur: float, scene_boundaries: list, out_wav: str = "build/bgm_sfx.wav") -> str:
    sr = 44100
    total_dur = max(2.0, float(total_dur))
    n_samples = int(sr * total_dur)
    t = np.linspace(0, total_dur, n_samples, endpoint=False)

    pulse = 0.72 + 0.28 * np.sin(2 * np.pi * (108.0 / 60.0) * t) ** 4
    bgm = (
        0.20 * np.sin(2 * np.pi * 110.0 * t)
        + 0.13 * np.sin(2 * np.pi * 164.81 * t)
        + 0.09 * np.sin(2 * np.pi * 220.0 * t)
        + 0.06 * np.sin(2 * np.pi * 329.63 * t)
    ) * pulse

    sfx = np.zeros_like(t)
    for b_sec in [0.0] + scene_boundaries:
        idx = int(b_sec * sr)
        w_len = int(0.45 * sr)
        if idx + w_len < n_samples:
            wt = np.linspace(0, 0.45, w_len)
            whoosh = np.random.normal(0, 1, w_len) * (np.sin(np.pi * wt / 0.45) ** 2) * 0.28
            chime = np.sin(2 * np.pi * (520 + 640 * np.exp(-wt * 18)) * wt) * np.exp(-wt * 16) * 0.25
            sfx[idx:idx + w_len] += whoosh + chime

    gain = 0.65 if AUDIO_MODE == "music" else 0.34
    mix = np.clip(bgm * gain + sfx * 0.65, -0.95, 0.95)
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
    cs = min(99, int(round((sec - int(sec)) * 100)))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_pro_captions(audio_path: str, ass_path: str = "build/captions.ass") -> str:
    from faster_whisper import WhisperModel
    segments, _ = WhisperModel("base.en", device="cpu", compute_type="int8").transcribe(
        audio_path, word_timestamps=True
    )
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: ViralPro,Montserrat ExtraBold,84,&H00FFFFFF,&H0040E4FE,&H00000000,&H99000000,-1,0,0,0,100,100,2,0,1,9,4,2,60,60,310,1\n\n"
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
                        "{\\c&H0040E4FE&\\fscx100\\fscy100\\t(0,70,\\fscx115\\fscy115)}"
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


def build_storyboard() -> dict:
    prompt = (
        "You are an elite Mathematical Film Director (combining 3Blue1Brown deep visual intuition + MindSphere crystal-clear calculus/algebra derivations).\n"
        "GOLDEN RULE: ONLY take inspiration from top viral math styles. NEVER copy any existing video.\n\n"
        "Design a MIND-BLOWING, cinema-grade 9:16 vertical math video lasting 100 to 135 seconds (1.5 to 2.25 minutes).\n"
        "Break it into EXACTLY 6 distinct, tightly-paced scenes:\n"
        "  Scene 1: Pattern-Interrupt Hook & Problem Reveal (instant motion, intriguing paradox/question).\n"
        "  Scene 2: Visual Intuition / Why Naive Methods Fail (build curiosity).\n"
        "  Scene 3: The Genius Trick / Key Transformation (SurroundingRectangle highlights, color-coded terms).\n"
        "  Scene 4: Deep Step-by-Step Derivation or Geometric Proof (Formula Callout Box, smooth morphs).\n"
        "  Scene 5: The 'Aha!' Simplification & Evaluation (clean substitution/cancellation).\n"
        "  Scene 6: Grand Finale — Glowing Cyan Boxed Answer + Visual Takeaway (stays visible, never fades to black).\n\n"
        f"REFERENCE INSPIRATION:\n{REFERENCES_TEXT if REFERENCES_TEXT else '3Blue1Brown & MindSphere'}\n"
        f"TOPIC: {TOPIC}\n"
        f"USER FEEDBACK TO APPLY: {FEEDBACK if FEEDBACK else 'None (First draft)'}\n\n"
        "Return STRICT JSON ONLY with keys:\n"
        "- 'title': short catchy title (max 5 words)\n"
        "- 'scenes': list of 6 objects, each with:\n"
        "   - 'scene_num': integer 1..6\n"
        "   - 'chapter_title': short 2-4 word header shown at top\n"
        "   - 'narration': 35 to 48 words of crisp, energetic English voiceover for this scene (no stage directions)\n"
        "   - 'target_duration': float between 16.0 and 22.0 seconds\n"
        "   - 'visual_plan': detailed Manim choreography (exact equations, colors #00F5D4/#FEE440/#F15BB5/#9B5DE5, boxes, graphs/shapes, and how they transition).\n"
    )
    return call_gemini_json(prompt, required_keys=("title", "scenes"), thinking_budget=24576)


def generate_scene_code(scene: dict, target_dur: float, video_title: str) -> str:
    prompt = (
        "You are a Master Manim Community Edition (v0.18+) Animator.\n"
        "Write a COMPLETE, BUG-FREE, RUNNABLE Python file for ONE scene of a 9:16 vertical math masterpiece.\n\n"
        f"VIDEO TITLE: {video_title}\n"
        f"SCENE {scene['scene_num']}/6 — {scene['chapter_title']}\n"
        f"EXACT TARGET DURATION: {target_dur:.2f} seconds (your animations + waits MUST total close to {target_dur:.2f}s!)\n"
        f"NARRATION BEING SPOKEN DURING THIS SCENE:\n{scene['narration']}\n\n"
        f"VISUAL CHOREOGRAPHY TO IMPLEMENT:\n{scene['visual_plan']}\n\n"
        "### STRICT TECHNICAL & AESTHETIC RULES:\n"
        "1. Start with `from manim import *` and define `class MathScene(Scene):`.\n"
        "2. Set `config.frame_width = 9`, `config.frame_height = 16`, `self.camera.background_color = '#090A0F'`.\n"
        "3. Keep the background clean and dark (no cluttered bright axes or giant overlapping background circles).\n"
        "4. SAFE ZONE & ZERO OVERLAP: Keep ALL text/equations/shapes inside x in [-3.8, 3.8] and y in [-3.8, 6.4]. "
        "Leave y < -4.0 completely empty for captions! Use `VGroup(...).arrange(DOWN, buff=0.65)` and `.scale_to_fit_width(min(m.width, 7.2))` so NOTHING ever clips or overlaps.\n"
        "5. MIND-BLOWING VISUALS: Use `MathTex` with color-coded substrings, `SurroundingRectangle(..., color='#F15BB5', corner_radius=0.14)` for active steps, "
        "rounded `Formula Box` callouts (`RoundedRectangle` + `MathTex`), smooth `TransformMatchingTex`, or glowing curves/vectors when geometric.\n"
        "6. NEVER duplicate text on top of itself! Always fade out or transform old terms cleanly. NEVER fade everything out to a blank black screen at the end.\n"
        f"PAST APPROVED STYLE SNIPPET:\n{STYLE_MEMORY[:1200] if STYLE_MEMORY else 'Set the gold standard!'}\n\n"
        "Return STRICT JSON ONLY with key 'manim_code'. Double-check all Python syntax and LaTeX escaping!"
    )
    res = call_gemini_json(prompt, required_keys=("manim_code",), thinking_budget=16384)
    return res["manim_code"]


def prepare_scene_task(sc: dict, video_title: str) -> dict:
    idx = int(sc["scene_num"])
    nar = str(sc.get("narration", "")).strip()
    wav_path = f"build/voice_{idx}.wav"
    if AUDIO_MODE == "voice" and nar:
        print(f"[Parallel AI] Generating voiceover for Scene {idx}...", flush=True)
        generate_voiceover(nar, wav_path)
        target_dur = get_duration(wav_path) + 0.45
    else:
        target_dur = float(sc.get("target_duration", 17.0))
    print(f"[Parallel AI] Coding Manim for Scene {idx} (target {target_dur:.2f}s)...", flush=True)
    code = generate_scene_code(sc, target_dur, video_title)
    return {
        "scene_num": idx,
        "narration": nar,
        "target_duration": target_dur,
        "manim_code": code,
    }


def render_single_scene(idx: int, code: str, target_dur: float, fps: int, res_str: str, quality_flag: str):
    py_path = f"build/scene_{idx}.py"
    media_dir = f"build/media_{idx}"
    with open(py_path, "w", encoding="utf-8") as f:
        f.write(code)

    for attempt in range(3):
        shutil.rmtree(media_dir, ignore_errors=True)
        cmd = [
            "manim", "--media_dir", media_dir,
            quality_flag, "-r", res_str, "--fps", str(fps),
            py_path, "MathScene", "-o", f"raw_{idx}.mp4",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            break
        print(f"[Scene {idx}] Manim error (attempt {attempt + 1}), auto-fixing...", flush=True)
        print(res.stderr[-700:], flush=True)
        with open(py_path, encoding="utf-8") as f:
            old_code = f.read()
        fixed = call_gemini_json(
            f"Fix this Manim Python error cleanly without breaking layout. Return ONLY JSON with key 'manim_code':\n{res.stderr[-1500:]}\nCODE:\n{old_code}",
            required_keys=("manim_code",),
            thinking_budget=8192,
        )
        code = fixed["manim_code"]
        with open(py_path, "w", encoding="utf-8") as f:
            f.write(code)
    else:
        raise RuntimeError(f"Scene {idx} failed Manim render after 3 attempts.")

    raw_mp4 = ""
    for root, _, files in os.walk(media_dir):
        if f"raw_{idx}.mp4" in files:
            raw_mp4 = os.path.join(root, f"raw_{idx}.mp4")
            break
    if not raw_mp4:
        raise FileNotFoundError(f"raw_{idx}.mp4 not found in {media_dir}")

    raw_dur = max(0.5, get_duration(raw_mp4))
    ratio = max(0.70, min(1.55, target_dur / raw_dur))
    synced_mp4 = f"build/synced_{idx}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", raw_mp4,
        "-vf", f"setpts={ratio:.4f}*PTS,tpad=stop_mode=clone:stop_duration=15,fps={fps}",
        "-t", f"{target_dur:.3f}",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        synced_mp4,
    ], check=True)
    return idx, synced_mp4, code


def main():
    os.makedirs("build", exist_ok=True)
    fps = 24 if MODE == "preview" else 60
    res_str = "540,960" if MODE == "preview" else "1080,1920"
    q_flag = "-ql" if MODE == "preview" else "-qh"
    render_workers = min(4, os.cpu_count() or 4)

    bundle_path = "build/scenes_bundle.json"
    pending_bundle = "build/pending_bundle.json"

    if MODE == "final" and os.path.exists(pending_bundle):
        print("Reusing approved multi-scene bundle for 1080p60 parallel final render...", flush=True)
        with open(pending_bundle, encoding="utf-8") as f:
            bundle = json.load(f)
    else:
        print("Stage 1: Architecting 6-scene cinema storyboard (Max Thinking)...", flush=True)
        plan = build_storyboard()
        scenes_data = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(prepare_scene_task, sc, plan["title"]) for sc in plan["scenes"]]
            for fut in as_completed(futs):
                scenes_data.append(fut.result())
        scenes_data.sort(key=lambda x: x["scene_num"])
        bundle = {"title": plan["title"], "scenes": scenes_data}
        with open(bundle_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2)

    print(f"Stage 2: Parallel Manim Rendering ({render_workers} workers, {res_str} @ {fps}fps)...", flush=True)
    rendered_map = {}
    with ThreadPoolExecutor(max_workers=render_workers) as pool:
        futs = [
            pool.submit(
                render_single_scene,
                int(sc["scene_num"]),
                sc["manim_code"],
                float(sc["target_duration"]),
                fps,
                res_str,
                q_flag,
            )
            for sc in bundle["scenes"]
        ]
        for fut in as_completed(futs):
            idx, synced_mp4, final_code = fut.result()
            rendered_map[idx] = (synced_mp4, final_code)
            print(f"[Parallel Render] Scene {idx} finished!", flush=True)

    synced_videos = []
    voice_files = []
    scene_boundaries = []
    elapsed = 0.0

    for sc in sorted(bundle["scenes"], key=lambda x: int(x["scene_num"])):
        idx = int(sc["scene_num"])
        target_dur = float(sc["target_duration"])
        synced_mp4, final_code = rendered_map[idx]
        sc["manim_code"] = final_code
        synced_videos.append(synced_mp4)

        if AUDIO_MODE == "voice":
            wav_path = f"build/voice_{idx}.wav"
            if not os.path.exists(wav_path) and sc["narration"]:
                generate_voiceover(sc["narration"], wav_path)
            if os.path.exists(wav_path):
                padded_wav = f"build/voice_pad_{idx}.wav"
                subprocess.run([
                    "ffmpeg", "-y", "-i", wav_path,
                    "-af", f"aresample=44100,apad=whole_dur={target_dur:.3f}",
                    "-t", f"{target_dur:.3f}", padded_wav,
                ], check=True)
                voice_files.append(padded_wav)

        elapsed += target_dur
        scene_boundaries.append(elapsed)

    with open(bundle_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    with open("build/scene.py", "w", encoding="utf-8") as f:
        f.write(bundle["scenes"][0]["manim_code"])

    with open("build/vlist.txt", "w", encoding="utf-8") as f:
        for v in synced_videos:
            f.write(f"file '{os.path.abspath(v)}'\n")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "build/vlist.txt", "-c", "copy", "build/video_master.mp4"], check=True)

    total_dur = get_duration("build/video_master.mp4")
    bgm_sfx = generate_cinematic_bgm_and_sfx(total_dur + 0.5, scene_boundaries[:-1])
    out = "build/preview.mp4" if MODE == "preview" else "build/final_short.mp4"
    crf = "27" if MODE == "preview" else "17"

    if AUDIO_MODE == "voice" and voice_files:
        with open("build/alist.txt", "w", encoding="utf-8") as f:
            for a in voice_files:
                f.write(f"file '{os.path.abspath(a)}'\n")
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "build/alist.txt", "-c", "copy", "build/voice_master.wav"], check=True)
        ass = generate_pro_captions("build/voice_master.wav")
        subprocess.run([
            "ffmpeg", "-y", "-i", "build/video_master.mp4", "-i", "build/voice_master.wav", "-i", bgm_sfx,
            "-filter_complex",
            f"[0:v]vignette=PI/7,eq=contrast=1.06:saturation=1.14,ass={ass}[v];"
            f"[1:a]aresample=44100,volume=1.32,asplit=2[vo_sc][vo_mix];"
            f"[2:a][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250[ducked];"
            f"[vo_mix][ducked]amix=inputs=2:duration=shortest:normalize=0[a]",
            "-map", "[v]", "-map", "[a]",
            "-t", f"{total_dur:.2f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", crf, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", out,
        ], check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-i", "build/video_master.mp4", "-i", bgm_sfx,
            "-filter_complex", "[0:v]vignette=PI/7,eq=contrast=1.06:saturation=1.14[v]",
            "-map", "[v]", "-map", "1:a",
            "-t", f"{total_dur:.2f}",
            "-c:v", "libx264", "-preset", "fast", "-crf", crf, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", out,
        ], check=True)

    print(f"MASTERED CINEMA VIDEO ({total_dur:.1f}s): {out}", flush=True)


if __name__ == "__main__":
    main()
