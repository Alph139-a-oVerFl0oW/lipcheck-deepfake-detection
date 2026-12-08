"""End-to-end job: download -> normalize -> track mouth -> analyze -> key frames."""

import json
import os
import shutil

import numpy as np

from . import analysis, audio, downloader, face

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _round(arr, nd=3):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in arr]


def run_job(job_dir, source, max_seconds, update, is_file=False):
    """`update(stage, progress, **extra)` reports progress back to the server."""
    meta = {}
    if is_file:
        update("Preparing upload", 0.05)
        src = source
        meta = {"title": os.path.basename(source), "webpage_url": None}
    else:
        update("Downloading video", 0.02)
        info = downloader.download(source, job_dir, max_seconds,
                                   progress=lambda p: update("Downloading video", 0.02 + 0.2 * p))
        src = info["path"]
        meta = {k: info.get(k) for k in ("title", "uploader", "duration", "webpage_url", "thumbnail")}

    update("Converting video", 0.24)
    norm = downloader.normalize(src, job_dir, max_seconds)
    # The converted copy is all we need from here on: drop the original (download or upload)
    if os.path.abspath(src) != os.path.abspath(norm["video"]):
        try:
            os.remove(src)
        except OSError:
            pass

    update("Tracking the mouth", 0.28)
    track = face.track_mouth(norm["video"], MODELS_DIR,
                             progress=lambda p: update("Tracking the mouth", 0.28 + 0.6 * p))
    if track["n"] == 0:
        raise RuntimeError("No frames could be read from the video.")
    fps = track["fps"]

    update("Analyzing audio", 0.9)
    env = speech = None
    if norm["audio"]:
        env, speech = audio.speech_envelope(norm["audio"], fps, track["n"])

    update("Scoring", 0.94)
    result = analysis.analyze(track, env, speech, fps)
    result["frames"] = []  # key-moment pictures are no longer shown

    # timeline for the chart (z-scored so both curves share an axis)
    def z(x, m):
        x = np.asarray(x, dtype=float)
        ok = m & np.isfinite(x)
        if ok.sum() < 2:
            return np.full(len(x), np.nan)
        y = (x - x[ok].mean()) / (x[ok].std() + 1e-9)
        y[~ok] = np.nan
        return y

    valid = track["valid"]
    result["timeline"] = {
        "fps": fps,
        "mouth": _round(z(track["open"], valid), 2),
        "audio": _round(z(env, np.ones(len(env), bool)), 2) if env is not None else None,
        "speech": [int(x) for x in speech] if speech is not None else None,
        "face": [int(x) for x in valid],
    }
    result["meta"] = meta
    result["has_audio"] = norm["audio"] is not None

    with open(os.path.join(job_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f)
    if norm["audio"]:
        try:
            os.remove(norm["audio"])
        except OSError:
            pass
    update("Done", 1.0)
    return result


def cleanup_old(jobs_root, max_age_s=24 * 3600, keep=()):
    """Delete job folders (videos, frames) older than max_age_s, except those in `keep`.

    Returns the number of folders removed.
    """
    import time

    if not os.path.isdir(jobs_root):
        return 0
    now, removed = time.time(), 0
    for d in os.listdir(jobs_root):
        p = os.path.join(jobs_root, d)
        if d in keep or not os.path.isdir(p):
            continue
        try:
            if now - os.path.getmtime(p) > max_age_s:
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed
