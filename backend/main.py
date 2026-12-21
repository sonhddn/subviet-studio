import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ==============================================================================
# CẤU HÌNH APP & CORS
# ==============================================================================
app = FastAPI(
    title="SubViet Studio Backend",
    description="API lấy video Douyin không logo, tách audio FFmpeg và nhận diện thoại tiếng Trung qua Groq Whisper.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "Content-Length", "Accept-Ranges"],
)

WORK_DIR = Path(tempfile.gettempdir()) / "subviet_studio_jobs"
WORK_DIR.mkdir(parents=True, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_WHISPER_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

MOBILE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
)
DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

# Lưu trạng thái job trong bộ nhớ
JOBS: Dict[str, Dict[str, Any]] = {}


class DouyinJobRequest(BaseModel):
    url: str


# ==============================================================================
# TIỆN ÍCH CHUNG
# ==============================================================================
def cleanup_old_jobs(max_age_seconds: int = 7200) -> None:
    """Dọn dẹp các job cũ hơn 2 tiếng để tránh đầy ổ cứng trên Render / HF Spaces."""
    now = time.time()
    for p in WORK_DIR.iterdir():
        if p.is_dir() and (now - p.stat().st_mtime) > max_age_seconds:
            shutil.rmtree(p, ignore_errors=True)
    stale_ids = [jid for jid, info in JOBS.items() if (now - info.get("created_at", now)) > max_age_seconds]
    for jid in stale_ids:
        JOBS.pop(jid, None)


def update_job(job_id: str, **kwargs: Any) -> None:
    if job_id in JOBS:
        JOBS[job_id].update(kwargs)


def sec_to_srt_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds or 0.0))
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = int(s % 60)
    ms = int(round((s - int(s)) * 1000)) % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def check_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "Thiếu FFmpeg trên máy chủ! Vui lòng cài đặt FFmpeg (Windows: winget install Gyan.FFmpeg | Linux: apt install ffmpeg)."
        )
    return ffmpeg_bin


def check_ytdlp() -> bool:
    return shutil.which("yt-dlp") is not None


def check_faster_whisper() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


# ==============================================================================
# LẤY VIDEO DOUYIN KHÔNG LOGO (KHÔNG CẦN ĐĂNG NHẬP)
# ==============================================================================
def extract_first_url(text: str) -> str:
    match = re.search(r"https?://[^\s]+", text.strip())
    if not match:
        raise ValueError("Link Douyin không hợp lệ. Vui lòng dán link có chứa http:// hoặc https://.")
    return match.group(0)


async def resolve_douyin_video_id(raw_url: str) -> tuple[str, str]:
    """Giải mã link rút gọn v.douyin.com sang link chuẩn và tách video_id."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=20.0, headers={"User-Agent": MOBILE_UA}) as client:
        resp = await client.get(raw_url)
        final_url = str(resp.url)

    patterns = [
        r"/video/(\d+)",
        r"/share/video/(\d+)",
        r"modal_id=(\d+)",
        r"/note/(\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, final_url)
        if m:
            return final_url, m.group(1)

    raise ValueError(
        "Không trích xuất được ID video từ link Douyin này. Có thể link đã hết hạn hoặc là bài viết ảnh/livestream."
    )


def download_via_ytdlp(url: str, out_path: Path) -> Optional[str]:
    """Thử tải video Douyin qua yt-dlp."""
    if not check_ytdlp():
        return None

    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-warnings",
        "--user-agent", DESKTOP_UA,
        "--referer", "https://www.douyin.com/",
        "-f", "best[ext=mp4]/best",
        "-o", str(out_path),
        "--print", "title",
        "--no-simulate",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 10_000:
        title = (proc.stdout or "").strip().splitlines()[0] if proc.stdout else "douyin_video"
        return title
    return None


async def download_via_iesdouyin_fallback(video_id: str, out_path: Path) -> str:
    """
    Fallback không cần đăng nhập:
    Lấy trang share di động của Douyin -> parse _ROUTER_DATA -> đổi playwm thành play (không logo).
    """
    share_url = f"https://www.iesdouyin.com/share/video/{video_id}/"
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=25.0,
        headers={"User-Agent": MOBILE_UA, "Referer": "https://www.iesdouyin.com/"},
    ) as client:
        page_resp = await client.get(share_url)
        if page_resp.status_code != 200:
            raise RuntimeError(f"Douyin trả về mã lỗi HTTP {page_resp.status_code} khi mở trang chia sẻ.")

        html = page_resp.text
        m = re.search(r"window\._ROUTER_DATA\s*=\s*(\{.*?\})\s*</script>", html, re.S)
        if not m:
            raise RuntimeError(
                "Không tìm thấy dữ liệu video trên trang chia sẻ Douyin (link hết hạn, video riêng tư hoặc IP server bị giới hạn)."
            )

        router_data = json.loads(m.group(1))
        loader_data = router_data.get("loaderData", {})
        item = None
        for val in loader_data.values():
            if isinstance(val, dict) and "videoInfoRes" in val:
                items = val["videoInfoRes"].get("item_list", [])
                if items:
                    item = items[0]
                    break

        if not item:
            raise RuntimeError("Video Douyin không tồn tại hoặc đã bị tác giả ẩn/xóa.")

        title = (item.get("desc") or f"douyin_{video_id}").strip()
        url_list = item.get("video", {}).get("play_addr", {}).get("url_list", [])
        if not url_list:
            raise RuntimeError("Không tìm thấy luồng phát MP4 trong dữ liệu Douyin.")

        no_wm_url = url_list[0].replace("playwm", "play")

        async with client.stream("GET", no_wm_url, headers={"User-Agent": MOBILE_UA}) as stream_resp:
            if stream_resp.status_code not in (200, 206):
                raise RuntimeError(f"Không tải được luồng video MP4 (HTTP {stream_resp.status_code}).")
            with open(out_path, "wb") as f:
                async for chunk in stream_resp.aiter_bytes(chunk_size=65536):
                    f.write(chunk)

        if not out_path.exists() or out_path.stat().st_size < 10_000:
            raise RuntimeError("File video tải về bị rỗng hoặc hỏng.")

        return title


# ==============================================================================
# TÁCH AUDIO FFMPEG & NHẬN DIỆN THOẠI GROQ WHISPER
# ==============================================================================
def extract_audio_mp3(input_media: Path, out_mp3: Path) -> float:
    """Tách audio mono 16kHz nén nhẹ (< 24MB cho Groq Whisper) và trả về duration (giây)."""
    ffmpeg_bin = check_ffmpeg()

    # Tách audio 48kbps trước
    cmd = [
        ffmpeg_bin, "-y",
        "-i", str(input_media),
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "48k",
        str(out_mp3),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not out_mp3.exists():
        raise RuntimeError(f"FFmpeg tách audio thất bại (file có thể không có track âm thanh): {proc.stderr[-300:]}")

    # Nếu > 24MB (video dài), nén xuống 24kbps để vừa giới hạn 25MB của Groq miễn phí
    if out_mp3.stat().st_size > 24 * 1024 * 1024:
        cmd_compact = [
            ffmpeg_bin, "-y",
            "-i", str(input_media),
            "-vn",
            "-acodec", "libmp3lame",
            "-ar", "16000",
            "-ac", "1",
            "-b:a", "24k",
            str(out_mp3),
        ]
        subprocess.run(cmd_compact, capture_output=True, text=True, timeout=180)

    # Lấy duration bằng ffprobe nếu có
    duration = 0.0
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        probe = subprocess.run(
            [ffprobe_bin, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp3)],
            capture_output=True,
            text=True,
        )
        try:
            duration = float((probe.stdout or "0").strip())
        except ValueError:
            duration = 0.0
    return duration


async def transcribe_with_groq(audio_path: Path) -> List[Dict[str, Any]]:
    if not GROQ_API_KEY:
        raise RuntimeError("Chưa cấu hình biến môi trường GROQ_API_KEY.")

    if audio_path.stat().st_size > 25 * 1024 * 1024:
        raise RuntimeError("File audio vượt quá giới hạn 25MB của Groq Whisper miễn phí. Hãy cắt ngắn video hơn.")

    async with httpx.AsyncClient(timeout=180.0) as client:
        with open(audio_path, "rb") as f:
            files = {"file": (audio_path.name, f, "audio/mpeg")}
            data = [
                ("model", GROQ_WHISPER_MODEL),
                ("language", "zh"),
                ("response_format", "verbose_json"),
                ("timestamp_granularities[]", "segment"),
            ]
            headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
            resp = await client.post(GROQ_WHISPER_URL, headers=headers, data=data, files=files)

    if resp.status_code in (401, 403):
        raise RuntimeError("GROQ_API_KEY không hợp lệ hoặc đã bị thu hồi. Vui lòng kiểm tra lại tại console.groq.com.")
    if resp.status_code == 429:
        raise RuntimeError("Groq API đang quá tải hoặc vượt giới hạn miễn phí (429). Vui lòng thử lại sau ít phút.")
    if resp.status_code != 200:
        raise RuntimeError(f"Groq Whisper trả về lỗi ({resp.status_code}): {resp.text[:300]}")

    payload = resp.json()
    segments = payload.get("segments") or []
    subtitles = []
    for idx, seg in enumerate(segments, start=1):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        subtitles.append({
            "index": idx,
            "start": sec_to_srt_timestamp(seg.get("start", 0.0)),
            "end": sec_to_srt_timestamp(seg.get("end", 0.0)),
            "zh": text,
            "vi": "",
        })
    return subtitles


def transcribe_with_faster_whisper_fallback(audio_path: Path) -> List[Dict[str, Any]]:
    from faster_whisper import WhisperModel

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), language="zh", vad_filter=True)
    subtitles = []
    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text:
            continue
        subtitles.append({
            "index": idx,
            "start": sec_to_srt_timestamp(seg.start),
            "end": sec_to_srt_timestamp(seg.end),
            "zh": text,
            "vi": "",
        })
    return subtitles


async def run_speech_to_text(audio_path: Path) -> tuple[List[Dict[str, Any]], str, List[str]]:
    warnings: List[str] = []
    if GROQ_API_KEY:
        try:
            subs = await transcribe_with_groq(audio_path)
            return subs, f"Groq ({GROQ_WHISPER_MODEL})", warnings
        except Exception as groq_err:
            if check_faster_whisper():
                warnings.append(f"Groq lỗi ({groq_err}), đã tự chuyển sang faster-whisper local.")
                subs = await asyncio.to_thread(transcribe_with_faster_whisper_fallback, audio_path)
                return subs, "faster-whisper (local fallback)", warnings
            raise groq_err

    if check_faster_whisper():
        subs = await asyncio.to_thread(transcribe_with_faster_whisper_fallback, audio_path)
        return subs, "faster-whisper (local)", warnings

    raise RuntimeError(
        "Chưa có GROQ_API_KEY (miễn phí tại console.groq.com) và cũng chưa cài faster-whisper trên server nên không thể nhận diện giọng nói."
    )


# ==============================================================================
# WORKER CHẠY NGẦM CHO JOB
# ==============================================================================
async def process_douyin_worker(job_id: str, raw_url: str) -> None:
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / "video.mp4"
    audio_path = job_dir / "audio.mp3"

    try:
        update_job(job_id, step="resolving_link", progress=15, message="Đang giải mã link Douyin...")
        clean_url = extract_first_url(raw_url)
        final_url, video_id = await resolve_douyin_video_id(clean_url)

        update_job(job_id, step="downloading_video", progress=35, message="Đang tải video không logo từ Douyin...")
        title = await asyncio.to_thread(download_via_ytdlp, final_url, video_path)
        if not title:
            title = await download_via_iesdouyin_fallback(video_id, video_path)

        update_job(job_id, step="extracting_audio", progress=58, message="Đang tách âm thanh bằng FFmpeg...")
        duration = await asyncio.to_thread(extract_audio_mp3, video_path, audio_path)

        update_job(job_id, step="transcribing", progress=80, message="Đang nhận diện thoại tiếng Trung bằng Whisper AI...")
        subtitles, engine, warnings = await run_speech_to_text(audio_path)

        if not subtitles:
            warnings.append("Không phát hiện lời thoại tiếng Trung rõ ràng trong video (có thể là video chỉ có nhạc nền).")

        update_job(
            job_id,
            status="completed",
            step="done",
            progress=100,
            message="Hoàn tất!",
            result={
                "job_id": job_id,
                "title": title,
                "video_url": f"/api/video/{job_id}",
                "duration": duration,
                "subtitles": subtitles,
                "engine": engine,
                "warnings": warnings,
            },
        )
    except Exception as exc:
        update_job(job_id, status="error", error=str(exc), message="Xử lý thất bại.")


async def process_upload_worker(job_id: str, media_path: Path, orig_name: str) -> None:
    job_dir = WORK_DIR / job_id
    audio_path = job_dir / "audio.mp3"

    try:
        update_job(job_id, step="extracting_audio", progress=45, message="Đang tách & chuẩn hóa audio bằng FFmpeg...")
        duration = await asyncio.to_thread(extract_audio_mp3, media_path, audio_path)

        update_job(job_id, step="transcribing", progress=78, message="Đang nhận diện thoại tiếng Trung bằng Whisper AI...")
        subtitles, engine, warnings = await run_speech_to_text(audio_path)

        if not subtitles:
            warnings.append("Không phát hiện lời thoại tiếng Trung trong file vừa tải lên.")

        update_job(
            job_id,
            status="completed",
            step="done",
            progress=100,
            message="Hoàn tất!",
            result={
                "job_id": job_id,
                "title": Path(orig_name).stem,
                "video_url": None,
                "duration": duration,
                "subtitles": subtitles,
                "engine": engine,
                "warnings": warnings,
            },
        )
    except Exception as exc:
        update_job(job_id, status="error", error=str(exc), message="Xử lý file local thất bại.")


# ==============================================================================
# API ROUTES
# ==============================================================================
@app.get("/")
@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "SubViet Studio Backend",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "yt_dlp": check_ytdlp(),
        "groq_configured": bool(GROQ_API_KEY),
        "faster_whisper_available": check_faster_whisper(),
    }


@app.post("/api/jobs/douyin")
async def create_douyin_job(payload: DouyinJobRequest, background_tasks: BackgroundTasks) -> Dict[str, str]:
    cleanup_old_jobs()
    if not payload.url.strip():
        raise HTTPException(status_code=400, detail="Vui lòng cung cấp link Douyin.")

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "step": "resolving_link",
        "progress": 5,
        "message": "Đã nhận yêu cầu, đang khởi tạo...",
        "error": None,
        "result": None,
        "created_at": time.time(),
    }
    background_tasks.add_task(process_douyin_worker, job_id, payload.url)
    return {"job_id": job_id}


@app.post("/api/jobs/upload")
async def create_upload_job(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> Dict[str, str]:
    cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename or "media.mp4").suffix or ".mp4"
    saved_path = job_dir / f"upload{ext}"
    with open(saved_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "step": "extracting_audio",
        "progress": 25,
        "message": "Đã nhận file, chuẩn bị tách âm thanh...",
        "error": None,
        "result": None,
        "created_at": time.time(),
    }
    background_tasks.add_task(process_upload_worker, job_id, saved_path, file.filename or "upload")
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình xử lý (job đã hết hạn hoặc không tồn tại).")
    return job


@app.get("/api/video/{job_id}")
def stream_downloaded_video(job_id: str):
    video_path = WORK_DIR / job_id / "video.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video không tồn tại hoặc đã bị dọn dẹp.")
    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=f"douyin_{job_id}.mp4",
    )
