import os
import json
import uuid
import shutil
import asyncio
import subprocess
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types
import edge_tts

app = FastAPI(title="Movie Myanmar Ai API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WORK_DIR = "/tmp/movie_myanmar_ai_jobs"
os.makedirs(WORK_DIR, exist_ok=True)

JOBS = {}
DEFAULT_GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")


class LinkRequest(BaseModel):
    url: str


def get_video_info(video_path: str):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", video_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(res.stdout)
    duration = float(data["format"]["duration"])
    width, height = 1280, 720
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            width = int(s["width"])
            height = int(s["height"])
            break
    return duration, width, height


def format_srt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02}:{mins:02}:{secs:02},{millis:03}"


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>index.html ဖိုင် မတွေ့ပါ။</h1>"


@app.post("/api/download-link")
async def download_video_link(req: LinkRequest):
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    out_template = os.path.join(job_dir, "input.%(ext)s")

    cmd = [
        "yt-dlp",
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "-o", out_template,
        req.url
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await proc.communicate()

    if proc.returncode != 0:
        raise HTTPException(status_code=400, detail=f"Link ဒေါင်းလုဒ်မရပါ: {stderr.decode()[:200]}")

    files = os.listdir(job_dir)
    if not files:
        raise HTTPException(status_code=400, detail="ဗီဒီယိုဖိုင် ရှာမတွေ့ပါ။")

    video_path = os.path.join(job_dir, files[0])
    duration, width, height = get_video_info(video_path)
    return {
        "file_id": job_id,
        "filename": files[0],
        "duration": round(duration, 2),
        "width": width,
        "height": height,
        "video_url": f"/api/file/{job_id}/{files[0]}"
    }


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    safe_name = "input.mp4"
    video_path = os.path.join(job_dir, safe_name)

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    duration, width, height = get_video_info(video_path)
    return {
        "file_id": job_id,
        "filename": file.filename,
        "duration": round(duration, 2),
        "width": width,
        "height": height,
        "video_url": f"/api/file/{job_id}/{safe_name}"
    }


@app.get("/api/file/{job_id}/{filename}")
async def get_file(job_id: str, filename: str):
    path = os.path.join(WORK_DIR, job_id, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


async def process_recap_pipeline(
    job_id: str,
    mode: str,
    aspect_ratio: str,
    output_lang: str,
    voice: str,
    speed: int,
    blur_boxes_json: str,
    cover_bottom: bool,
    enable_subtitles: bool,
    font_size: int,
    outline_color: str,
    outline_width: int,
    is_bold: bool,
    has_box: bool,
    sub_y_percent: int,
    custom_api_key: str
):
    job_dir = os.path.join(WORK_DIR, job_id)
    input_video = os.path.join(job_dir, "input.mp4")

    try:
        JOBS[job_id] = {"progress": 10, "step": 1, "status": "processing", "message": "အသံနဲ့ ဗီဒီယိုအသေး ပြင်ဆင်နေတယ်..."}
        duration, orig_w, orig_h = get_video_info(input_video)

        compressed_audio = os.path.join(job_dir, "audio_low.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-i", input_video,
            "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k",
            compressed_audio
        ], check=True)

        JOBS[job_id] = {"progress": 30, "step": 2, "status": "processing", "message": "Movie Myanmar Ai မှ ဇာတ်လမ်းနားထောင်ပြီး Script ရေးနေတယ်..."}

        api_key = custom_api_key.strip() if custom_api_key.strip() else DEFAULT_GEMINI_KEY
        if not api_key:
            raise Exception("Gemini API Key ထည့်သွင်းထားခြင်း မရှိပါ။ Settings သို့မဟုတ် Own Key တွင် ထည့်ပါ။")

        client = genai.Client(api_key=api_key)
        uploaded_audio = client.files.upload(file=compressed_audio)

        lang_instruction = "သဘာဝကျသော မြန်မာစကားပြောဟန် (Movie Recap ဇာတ်လမ်းပြောဟန်)"
        if output_lang == "English":
            lang_instruction = "Engaging English movie recap narration style"
        elif output_lang == "Thai":
            lang_instruction = "Natural Thai movie recap storytelling style"

        prompt = f"""
        Listen to this movie/drama clip (duration: {duration:.1f} seconds).
        Create a complete {mode} script in {lang_instruction}.
        Break the narration into short, punchy subtitle lines (max 10-14 words per segment) that cover the full timeline from 0.0 to {duration:.1f} seconds.
        Return ONLY valid JSON array in this exact format without markdown:
        [
          {{"start": 0.0, "end": 4.5, "text": "..."}},
          {{"start": 4.5, "end": 9.0, "text": "..."}}
        ]
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded_audio, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4
            )
        )

        segments = json.loads(response.text)
        if not segments:
            raise Exception("AI မှ Script ထုတ်ယူ၍ မရပါ။")

        JOBS[job_id] = {"progress": 55, "step": 3, "status": "processing", "message": "မြန်မာ AI အသံသွင်းနေတယ်..."}

        voice_map = {
            "Thiha": "my-MM-ThihaNeural",
            "Nilar": "my-MM-NilarNeural"
        }
        selected_voice = voice_map.get(voice, "my-MM-ThihaNeural")
        rate_str = f"{speed:+d}%"

        srt_lines = []
        concat_list_path = os.path.join(job_dir, "audio_concat.txt")
        current_time = 0.0

        with open(concat_list_path, "w", encoding="utf-8") as concat_f:
            for idx, seg in enumerate(segments):
                text = seg.get("text", "").strip()
                if not text:
                    continue
                seg_mp3 = os.path.join(job_dir, f"seg_{idx}.mp3")
                communicate = edge_tts.Communicate(text, selected_voice, rate=rate_str)
                await communicate.save(seg_mp3)

                seg_dur, _, _ = get_video_info(seg_mp3)
                start_t = current_time
                end_t = current_time + seg_dur
                current_time = end_t

                srt_lines.append(f"{idx+1}\n{format_srt_time(start_t)} --> {format_srt_time(end_t)}\n{text}\n")
                concat_f.write(f"file '{seg_mp3}'\n")

        full_tts_mp3 = os.path.join(job_dir, "full_tts.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", concat_list_path, "-c", "copy", full_tts_mp3
        ], check=True)

        srt_path = os.path.join(job_dir, "subtitles.srt")
        with open(srt_path, "w", encoding="utf-8") as srt_f:
            srt_f.write("\n".join(srt_lines))

        JOBS[job_id] = {"progress": 75, "step": 3, "status": "processing", "message": "ဗီဒီယိုနဲ့ စာတန်းထိုး Render ထုတ်နေတယ်..."}

        target_sizes = {
            "9:16": (720, 1280),
            "1:1": (720, 720),
            "4:5": (720, 900),
            "16:9": (1280, 720),
            "original": (orig_w - (orig_w % 2), orig_h - (orig_h % 2))
        }
        tw, th = target_sizes.get(aspect_ratio, (720, 1280))

        filters = []
        filters.append(f"[0:v]split=2[bg][fg]")
        filters.append(f"[bg]scale={tw}:{th}:force_original_aspect_ratio=increase,crop={tw}:{th},boxblur=25:5[bg_blur]")
        filters.append(f"[fg]scale={tw}:{th}:force_original_aspect_ratio=decrease[fg_scaled]")
        filters.append(f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2[v_base]")

        last_v = "v_base"

        blur_boxes = json.loads(blur_boxes_json) if blur_boxes_json else []
        if cover_bottom:
            blur_boxes.append({"x": 0.05, "y": 0.78, "w": 0.90, "h": 0.12})

        for b_idx, box in enumerate(blur_boxes):
            bx = max(0, int(box["x"] * tw))
            by = max(0, int(box["y"] * th))
            bw = max(10, min(tw - bx, int(box["w"] * tw)))
            bh = max(10, min(th - by, int(box["h"] * th)))
            filters.append(f"[{last_v}]split=2[v_main_{b_idx}][v_crop_{b_idx}]")
            filters.append(f"[v_crop_{b_idx}]crop={bw}:{bh}:{bx}:{by},boxblur=15:3[blurred_{b_idx}]")
            filters.append(f"[v_main_{b_idx}][blurred_{b_idx}]overlay={bx}:{by}[v_after_b_{b_idx}]")
            last_v = f"v_after_b_{b_idx}"

        if enable_subtitles:
            hex_clean = outline_color.lstrip("#")
            r, g, b = hex_clean[0:2], hex_clean[2:4], hex_clean[4:6]
            ass_outline = f"&H00{b}{g}{r}"
            border_style = 3 if has_box else 1
            bold_val = 1 if is_bold else 0
            margin_v = int((100 - sub_y_percent) / 100 * th)
            escaped_srt = srt_path.replace("\\", "/").replace(":", "\\:")

            style_str = (
                f"FontName=Noto Sans Myanmar,FontSize={font_size},"
                f"PrimaryColour=&H00FFFFFF,OutlineColour={ass_outline},"
                f"BackColour=&H80000000,BorderStyle={border_style},"
                f"Outline={outline_width},Shadow=0,Bold={bold_val},"
                f"Alignment=2,MarginV={margin_v}"
            )
            filters.append(f"[{last_v}]subtitles='{escaped_srt}':force_style='{style_str}'[v_out]")
            last_v = "v_out"

        filter_complex = ";".join(filters)
        output_video = os.path.join(job_dir, "MovieMyanmarAi_Output.mp4")

        tts_dur, _, _ = get_video_info(full_tts_mp3)
        final_dur = max(duration, tts_dur)

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", input_video,
            "-i", full_tts_mp3,
            "-filter_complex", filter_complex,
            "-map", f"[{last_v}]",
            "-map", "1:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
            "-c:a", "aac", "-b:a", "128k",
            "-t", str(final_dur),
            output_video
        ]

        subprocess.run(ffmpeg_cmd, check=True)

        JOBS[job_id] = {
            "progress": 100,
            "step": 4,
            "status": "completed",
            "message": "Movie Myanmar Ai မှ ဗီဒီယို ထုတ်လုပ်မှု ပြီးစီးပါပြီ!",
            "download_url": f"/api/file/{job_id}/MovieMyanmarAi_Output.mp4",
            "script": segments
        }

    except Exception as e:
        JOBS[job_id] = {
            "progress": 0,
            "step": 0,
            "status": "error",
            "message": f"Error ဖြစ်ပွားပါသည်: {str(e)}"
        }


@app.post("/api/generate")
async def start_generation(
    background_tasks: BackgroundTasks,
    file_id: str = Form(...),
    mode: str = Form("AI Recap"),
    aspect_ratio: str = Form("9:16"),
    output_lang: str = Form("မြန်မာ"),
    voice: str = Form("Thiha"),
    speed: int = Form(20),
    blur_boxes: str = Form("[]"),
    cover_bottom: bool = Form(False),
    enable_subtitles: bool = Form(True),
    font_size: int = Form(18),
    outline_color: str = Form("#000000"),
    outline_width: int = Form(3),
    is_bold: bool = Form(True),
    has_box: bool = Form(False),
    sub_y_percent: int = Form(82),
    custom_api_key: str = Form("")
):
    job_dir = os.path.join(WORK_DIR, file_id)
    if not os.path.exists(job_dir):
        raise HTTPException(status_code=404, detail="ဗီဒီယိုဖိုင် မတွေ့ပါ။ ပြန်တင်ပေးပါ။")

    JOBS[file_id] = {"progress": 2, "step": 1, "status": "processing", "message": "စတင်နေပါပြီ..."}

    background_tasks.add_task(
        process_recap_pipeline,
        file_id, mode, aspect_ratio, output_lang, voice, speed,
        blur_boxes, cover_bottom, enable_subtitles, font_size,
        outline_color, outline_width, is_bold, has_box, sub_y_percent,
        custom_api_key
    )
    return {"job_id": file_id}
