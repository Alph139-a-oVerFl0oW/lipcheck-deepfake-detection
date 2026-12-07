"""FastAPI server: paste a YouTube / Facebook link, get a lip-sync deepfake report."""

import os
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import downloader, pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS_DIR = os.environ.get("JOBS_DIR", os.path.join(ROOT, "jobs"))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
JOB_TTL = int(os.environ.get("JOB_TTL_SECONDS", str(24 * 3600)))       # delete old reports
MAX_SECONDS = int(os.environ.get("MAX_SECONDS_LIMIT", "300"))           # longest clip allowed
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))
CLEANUP_INTERVAL = int(os.environ.get("CLEANUP_INTERVAL_SECONDS", "600"))  # background cleanup every 10 min
MIN_FREE_DISK_MB = int(os.environ.get("MIN_FREE_DISK_MB", "500"))         # refuse new jobs below this
os.makedirs(JOBS_DIR, exist_ok=True)

jobs = {}
lock = threading.Lock()
BUSY_MSG = ("The server is busy right now and has no room for another video. "
            "Please try again in a few minutes.")


def cleanup_once():
    """Remove expired report folders and forget their jobs. Never touches queued/running jobs."""
    now = time.time()
    with lock:
        active = {k for k, j in jobs.items() if j["status"] in ("queued", "running")}
        for k in [k for k, j in jobs.items() if k not in active and now - j["created"] > JOB_TTL]:
            jobs.pop(k, None)
    return pipeline.cleanup_old(JOBS_DIR, JOB_TTL, keep=active)


def free_disk_mb():
    return shutil.disk_usage(JOBS_DIR).free / (1 << 20)


def ensure_disk_space(extra_mb=0):
    """Raise 503 with a friendly message if the disk is nearly full (after trying a cleanup)."""
    need = MIN_FREE_DISK_MB + extra_mb
    if free_disk_mb() >= need:
        return
    cleanup_once()
    if free_disk_mb() < need:
        raise HTTPException(503, BUSY_MSG)


def _cleanup_loop(stop):
    while not stop.wait(CLEANUP_INTERVAL):
        try:
            n = cleanup_once()
            if n:
                print(f"[cleanup] removed {n} old report folder(s)", flush=True)
        except Exception:  # never let the cleaner crash the server
            traceback.print_exc()


@asynccontextmanager
async def lifespan(_app):
    cleanup_once()
    stop = threading.Event()
    t = threading.Thread(target=_cleanup_loop, args=(stop,), daemon=True, name="job-cleanup")
    t.start()
    yield
    stop.set()


app = FastAPI(title="LipCheck — Deepfake Mouth Detector", lifespan=lifespan)

# The frontend may be hosted elsewhere (e.g. GitHub Pages), so allow it to call the API.
_origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["*"])

executor = ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS", "1")))


class AnalyzeRequest(BaseModel):
    url: str
    max_seconds: int = 60


def _clamp(s):
    return max(5, min(int(s), MAX_SECONDS))


def _start(source, max_seconds, is_file=False, job_id=None):
    job_id = job_id or uuid.uuid4().hex[:12]
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    with lock:
        jobs[job_id] = {"id": job_id, "status": "queued", "stage": "Waiting in queue", "progress": 0.0,
                        "source": None if is_file else source, "created": time.time()}

    def update(stage, progress, **kw):
        with lock:
            jobs[job_id].update(stage=stage, progress=round(progress, 3), status="running", **kw)

    def work():
        try:
            result = pipeline.run_job(job_dir, source, max_seconds, update, is_file=is_file)
            with lock:
                jobs[job_id].update(status="done", stage="Done", progress=1.0, result=result)
        except Exception as exc:
            traceback.print_exc()
            with lock:
                jobs[job_id].update(status="error", error=str(exc) or exc.__class__.__name__)

    executor.submit(work)
    return job_id


@app.get("/healthz")
def healthz():
    with lock:
        active = sum(j["status"] in ("queued", "running") for j in jobs.values())
    return {"ok": True, "active_jobs": active, "free_disk_mb": int(free_disk_mb())}


@app.get("/api/config")
def config():
    return {"max_seconds": MAX_SECONDS, "max_upload_mb": MAX_UPLOAD_MB}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    url = req.url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise HTTPException(400, "Please paste a full link starting with https://")
    if not downloader.is_supported_url(url) and os.environ.get("ALLOW_ANY_SITE") != "1":
        raise HTTPException(400, "Only YouTube and Facebook links are supported.")
    if downloader.is_fb_short_link(url):
        raise HTTPException(400, downloader.FB_SHORT_LINK_MSG)
    ensure_disk_space()
    return {"job_id": _start(url, _clamp(req.max_seconds))}


@app.post("/api/analyze-file")
async def analyze_file(file: UploadFile = File(...), max_seconds: int = Form(60)):
    ensure_disk_space(extra_mb=MAX_UPLOAD_MB)
    job_id = uuid.uuid4().hex[:12]
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    ext = re.sub(r"[^A-Za-z0-9.]", "", os.path.splitext(file.filename or "")[1])[:8] or ".mp4"
    path = os.path.join(job_dir, "upload" + ext)
    size = 0
    try:
        with open(path, "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * (1 << 20):
                    raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
                f.write(chunk)
    except BaseException:
        shutil.rmtree(job_dir, ignore_errors=True)  # don't leave half-written uploads behind
        raise
    return {"job_id": _start(path, _clamp(max_seconds), is_file=True, job_id=job_id)}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown job (the server may have restarted). Please analyze the video again.")
        return JSONResponse({k: v for k, v in job.items()})


def _job_file(job_id, name):
    if not job_id.isalnum() or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "bad path")
    p = os.path.join(JOBS_DIR, job_id, name)
    if not os.path.exists(p):
        raise HTTPException(404, "not found")
    return p


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str):
    return FileResponse(_job_file(job_id, "video.mp4"), media_type="video/mp4")


@app.get("/api/jobs/{job_id}/frames/{name}")
def job_frame(job_id: str, name: str):
    if not re.fullmatch(r"frame_\d{1,2}\.jpg", name):
        raise HTTPException(404, "not found")
    return FileResponse(_job_file(job_id, name), media_type="image/jpeg")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/config.js")
def config_js():
    return FileResponse(os.path.join(STATIC, "config.js"), media_type="application/javascript")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
