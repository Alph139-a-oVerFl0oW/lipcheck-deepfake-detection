"""Per-frame mouth measurements using MediaPipe face landmarks.

Works with both MediaPipe APIs:
  * legacy  `mp.solutions.face_mesh`   (mediapipe <= 0.10.2x)
  * current `mediapipe.tasks` FaceLandmarker (model downloaded on first use)
"""

import os
import urllib.request

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
LIPS = OUTER_LIPS + INNER_LIPS
LEFT_EYE_OUT, RIGHT_EYE_OUT = 33, 263
EYE_REGION = [33, 133, 263, 362, 70, 105, 107, 336, 334, 300, 145, 374, 159, 386]
NOSE_TIP = 1


MAX_FACES = int(os.environ.get("MAX_FACES", "3"))  # people tracked at once; the speaker is picked among them


class Landmarker:
    def __init__(self, models_dir, max_faces=MAX_FACES):
        import mediapipe as mp

        self.mp = mp
        self.mode = None
        try:
            fm = mp.solutions.face_mesh  # raises AttributeError on new mediapipe
            self.impl = fm.FaceMesh(static_image_mode=False, max_num_faces=max_faces, refine_landmarks=False,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.mode = "solutions"
        except Exception:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision

            os.makedirs(models_dir, exist_ok=True)
            path = os.path.join(models_dir, "face_landmarker.task")
            if not os.path.exists(path) or os.path.getsize(path) < 1000:
                urllib.request.urlretrieve(MODEL_URL, path + ".part")
                os.replace(path + ".part", path)
            with open(path, "rb") as f:  # buffer avoids Windows path issues
                buf = f.read()
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_buffer=buf),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=max_faces,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.impl = vision.FaceLandmarker.create_from_options(opts)
            self.mode = "tasks"

    def detect_all(self, rgb, ts_ms):
        """All faces in the frame, each as a (468, 2) array of pixel coordinates."""
        h, w = rgb.shape[:2]
        if self.mode == "solutions":
            res = self.impl.process(rgb)
            faces = [f.landmark for f in (res.multi_face_landmarks or [])]
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self.impl.detect_for_video(img, int(ts_ms))
            faces = res.face_landmarks or []
        return [np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32) for lm in faces]

    def detect(self, rgb, ts_ms):
        faces = self.detect_all(rgb, ts_ms)
        return faces[0] if faces else None

    def close(self):
        try:
            self.impl.close()
        except Exception:
            pass


def _crop(gray, pts, pad, scale, out_size=None):
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
    x1, y1 = int(min(gray.shape[1], x1 + pw)), int(min(gray.shape[0], y1 + ph))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, (x0, y0, x1, y1)
    c = gray[y0:y1, x0:x1]
    if out_size is not None:
        c = cv2.resize(c, out_size, interpolation=cv2.INTER_AREA)
    else:
        c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return c, (x0, y0, x1, y1)


def _sharp(img):
    return float(cv2.Laplacian(img.astype(np.float32), cv2.CV_32F).var())


def _face_row(gray, pts, prev):
    """Mouth measurements for one face. `prev` holds this person's crops from the previous frame."""
    le, re_ = pts[LEFT_EYE_OUT], pts[RIGHT_EYE_OUT]
    iod = float(np.linalg.norm(re_ - le))
    if iod <= 12:  # face too small to say anything about the mouth
        return None, None
    # pose-normalised lip shape (remove translation, rotation, scale)
    ang = np.arctan2(re_[1] - le[1], re_[0] - le[0])
    R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
    centre = (le + re_) / 2
    lips = ((pts[LIPS] - centre) @ R.T) / iod

    s = 64.0 / iod  # same pixel scale for mouth & eye crops -> comparable sharpness
    mc, mbox = _crop(gray, pts[OUTER_LIPS], 0.25, s)
    ec, _ = _crop(gray, pts[EYE_REGION], 0.15, s)
    ms, _ = _crop(gray, pts[OUTER_LIPS], 0.25, None, (64, 32))
    es, _ = _crop(gray, pts[EYE_REGION], 0.15, None, (96, 32))
    if mc is None or ec is None or ms is None or es is None:
        return None, None
    ms, es = ms.astype(np.float32), es.astype(np.float32)
    pm, pe = prev if prev else (None, None)
    row = {
        "valid": True,
        "open": float(np.linalg.norm(pts[13] - pts[14]) / iod),
        "width": float(np.linalg.norm(pts[61] - pts[291]) / iod),
        "lips": lips.astype(np.float32),
        "mouth_sharp": _sharp(mc), "eye_sharp": _sharp(ec),
        "mouth_diff": float(np.mean(np.abs(ms - pm))) if pm is not None else np.nan,
        "eye_diff": float(np.mean(np.abs(es - pe))) if pe is not None else np.nan,
        "box": [int(v) for v in mbox], "iod": iod,
        "centre": centre.astype(np.float32),
    }
    return row, (ms, es)


def _assign(tracks, faces, frame, max_gap):
    """Match this frame's faces to existing people (nearest eye centre), or start new tracks."""
    live = [t for t in tracks if frame - t["last"] <= max_gap]
    pairs = []
    for fi, pts in enumerate(faces):
        c = (pts[LEFT_EYE_OUT] + pts[RIGHT_EYE_OUT]) / 2
        iod = float(np.linalg.norm(pts[RIGHT_EYE_OUT] - pts[LEFT_EYE_OUT])) or 1.0
        for ti, t in enumerate(live):
            d = float(np.linalg.norm(c - t["centre"]))
            if d < 0.8 * max(iod, t["iod"]):
                pairs.append((d, fi, ti))
    pairs.sort()
    used_f, used_t, out = set(), set(), {}
    for _d, fi, ti in pairs:
        if fi in used_f or ti in used_t:
            continue
        used_f.add(fi)
        used_t.add(ti)
        out[fi] = live[ti]
    for fi, pts in enumerate(faces):
        if fi not in out:
            t = {"id": len(tracks), "rows": {}, "prev": None, "last": frame,
                 "centre": (pts[LEFT_EYE_OUT] + pts[RIGHT_EYE_OUT]) / 2, "iod": 1.0}
            tracks.append(t)
            out[fi] = t
    return out


def _rolling_std(x, win):
    """Centred rolling standard deviation that ignores NaNs (NaN where there is too little data)."""
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    k = np.ones(win)
    n = np.convolve(ok.astype(float), k, "same")
    s1 = np.convolve(v, k, "same")
    s2 = np.convolve(v * v, k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        var = s2 / n - (s1 / n) ** 2
    out = np.sqrt(np.clip(var, 0, None))
    out[n < max(3, win // 3)] = np.nan
    return out


def choose_speaker(tracks, n, fps):
    """For every frame, pick the visible person whose mouth is moving most (the likely speaker).

    Uses mouth movement only, never the audio, so a faked speaker cannot "win" by matching the
    voice. A hysteresis keeps the choice stable instead of flickering between people.
    Returns a list with one track (or None) per frame.
    """
    win = max(5, int(1.5 * fps)) | 1
    min_len = max(3, int(0.3 * fps))
    usable = [t for t in tracks if len(t["rows"]) >= min_len] or tracks
    act = {}
    for t in usable:
        o = np.full(n, np.nan)
        for i, r in t["rows"].items():
            o[i] = r["open"]
        act[t["id"]] = _rolling_std(o, win)

    def score(t, i):
        a = act[t["id"]][i]
        return (0.0 if not np.isfinite(a) else a) + 1e-5 * t["rows"][i]["iod"]

    chosen, cur = [None] * n, None
    for i in range(n):
        present = [t for t in usable if i in t["rows"]]
        if not present:
            continue
        if len(present) == 1:
            cur = present[0]
        else:
            best = max(present, key=lambda t, i=i: score(t, i))
            cur_here = cur is not None and any(t is cur for t in present)
            if not cur_here or score(best, i) > 1.35 * score(cur, i) + 1e-4:
                cur = best
        chosen[i] = cur
    return chosen


def track_mouth(video_path, models_dir, progress=None):
    """Run landmarks on every frame and return per-frame arrays for the person who is speaking."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    lmk = Landmarker(models_dir)
    max_gap = int(fps)  # a person may disappear for up to 1 s and keep their identity

    tracks, faces_per_frame = [], []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = i * 1000.0 / fps
            faces = lmk.detect_all(rgb, ts) if hasattr(lmk, "detect_all") else \
                [f for f in [lmk.detect(rgb, ts)] if f is not None]
            faces_per_frame.append(len(faces))
            if faces:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for fi, t in _assign(tracks, faces, i, max_gap).items():
                    prev = t["prev"] if t["last"] == i - 1 else None
                    row, crops = _face_row(gray, faces[fi], prev)
                    t["last"] = i
                    t["centre"] = (faces[fi][LEFT_EYE_OUT] + faces[fi][RIGHT_EYE_OUT]) / 2
                    if row is not None:
                        t["iod"] = row["iod"]
                        t["rows"][i] = row
                        t["prev"] = crops
                    else:
                        t["prev"] = None
            i += 1
            if progress and i % 10 == 0:
                progress(min(i / total, 1.0))
    finally:
        cap.release()
        lmk.close()

    n = len(faces_per_frame)
    chosen = choose_speaker(tracks, n, fps)

    keys = ("open", "width", "mouth_sharp", "eye_sharp", "mouth_diff", "eye_diff", "iod")
    nan = np.full(n, np.nan)
    out = {k: nan.copy() for k in keys}
    out["valid"] = np.zeros(n, dtype=bool)
    out["lips"] = np.full((n, len(LIPS), 2), np.nan, dtype=np.float32)
    out["box"] = [None] * n
    out["speaker"] = np.full(n, -1, dtype=int)
    prev_id = None
    for j, t in enumerate(chosen):
        if t is None:
            prev_id = None
            continue
        r = t["rows"][j]
        out["valid"][j] = True
        for k in keys:
            out[k][j] = r[k]
        if prev_id is not None and prev_id != t["id"]:
            out["mouth_diff"][j] = np.nan  # no frame-to-frame change across a change of person
        out["lips"][j] = r["lips"]
        out["box"][j] = r["box"]
        out["speaker"][j] = t["id"]
        prev_id = t["id"]

    fpf = np.array(faces_per_frame) if n else np.zeros(0)
    out["multi_face_frac"] = float(np.mean(fpf >= 2)) if n else 0.0
    out["max_faces"] = int(fpf.max()) if n else 0
    out["fps"] = fps
    out["n"] = n
    return out
