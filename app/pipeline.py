"""End-to-end job: download -> normalize -> track mouth -> analyze -> key frames."""

import json
import os
import shutil

import cv2
import numpy as np

from . import analysis, audio, downloader, face

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _round(arr, nd=3):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in arr]


def save_key_frames(video, track, segments, out_dir, k=3):
    """Grab frames from the most suspicious moments and draw the mouth box."""
    n, fps = track["n"], track["fps"]
    cand = sorted([s for s in segments if s["suspicion"] and s["suspicion"] > 0.3],
                  key=lambda s: -s["suspicion"])
    times = []
    for s in cand:
        t = (s["start"] + s["end"]) / 2
        if all(abs(t - u) > 2.5 for u in times):
            times.append(t)
        if len(times) >= k:
            break
    if not times:  # nothing flagged: show evenly spaced samples
        valid_idx = np.where(track["valid"])[0]
        if len(valid_idx):
            times = [valid_idx[int(q * (len(valid_idx) - 1))] / fps for q in (0.2, 0.5, 0.8)]

    cap = cv2.VideoCapture(video)
    out = []
    for t in times:
        idx = int(round(t * fps))
        # nearest frame with a tracked face
        best = None
        for d in range(0, int(fps)):
            for j in (idx - d, idx + d):
                if 0 <= j < n and track["box"][j] is not None:
                    best = j
                    break
            if best is not None:
                break
        if best is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, best)
        ok, frame = cap.read()
        if not ok:
            continue
        x0, y0, x1, y1 = track["box"][best]
        flagged = bool(cand) and t in [((s["start"] + s["end"]) / 2) for s in cand]
        color = (60, 60, 240) if flagged else (120, 200, 90)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        # zoomed mouth inset in the corner
        crop = frame[max(0, y0):y1, max(0, x0):x1]
        if crop.size:
            inset_w = max(120, frame.shape[1] // 4)
            inset = cv2.resize(crop, (inset_w, int(inset_w * crop.shape[0] / max(crop.shape[1], 1))))
            ih, iw = inset.shape[:2]
            if ih < frame.shape[0] - 20 and iw < frame.shape[1] - 20:
                frame[10:10 + ih, frame.shape[1] - 10 - iw:frame.shape[1] - 10] = inset
                cv2.rectangle(frame, (frame.shape[1] - 10 - iw, 10), (frame.shape[1] - 10, 10 + ih), color, 2)
        name = f"frame_{len(out)}.jpg"
        cv2.imwrite(os.path.join(out_dir, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append({"t": round(best / fps, 2), "file": name, "flagged": flagged})
    cap.release()
    return out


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
    result["frames"] = save_key_frames(norm["video"], track, result["segments"], job_dir)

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
