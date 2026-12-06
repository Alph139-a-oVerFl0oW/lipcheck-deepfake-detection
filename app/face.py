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


class Landmarker:
    def __init__(self, models_dir):
        import mediapipe as mp

        self.mp = mp
        self.mode = None
        try:
            fm = mp.solutions.face_mesh  # raises AttributeError on new mediapipe
            self.impl = fm.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False,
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
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.impl = vision.FaceLandmarker.create_from_options(opts)
            self.mode = "tasks"

    def detect(self, rgb, ts_ms):
        h, w = rgb.shape[:2]
        if self.mode == "solutions":
            res = self.impl.process(rgb)
            if not res.multi_face_landmarks:
                return None
            lm = res.multi_face_landmarks[0].landmark
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self.impl.detect_for_video(img, int(ts_ms))
            if not res.face_landmarks:
                return None
            lm = res.face_landmarks[0]
        return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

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


def track_mouth(video_path, models_dir, progress=None):
    """Run landmarks on every frame and return a dict of per-frame arrays."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    lmk = Landmarker(models_dir)

    rows = []
    prev_m = prev_e = None
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pts = lmk.detect(rgb, i * 1000.0 / fps)
            row = {"valid": False}
            if pts is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                le, re_ = pts[LEFT_EYE_OUT], pts[RIGHT_EYE_OUT]
                iod = float(np.linalg.norm(re_ - le))
                if iod > 12:  # face large enough to say anything about the mouth
                    # pose-normalised lip shape (remove translation, rotation, scale)
                    ang = np.arctan2(re_[1] - le[1], re_[0] - le[0])
                    R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
                    centre = (le + re_) / 2
                    lips = ((pts[LIPS] - centre) @ R.T) / iod

                    opening = float(np.linalg.norm(pts[13] - pts[14]) / iod)
                    width = float(np.linalg.norm(pts[61] - pts[291]) / iod)

                    s = 64.0 / iod  # same pixel scale for mouth & eye crops -> comparable sharpness
                    mc, mbox = _crop(gray, pts[OUTER_LIPS], 0.25, s)
                    ec, _ = _crop(gray, pts[EYE_REGION], 0.15, s)
                    ms, _ = _crop(gray, pts[OUTER_LIPS], 0.25, None, (64, 32))
                    es, _ = _crop(gray, pts[EYE_REGION], 0.15, None, (96, 32))
                    if mc is not None and ec is not None and ms is not None and es is not None:
                        ms = ms.astype(np.float32)
                        es = es.astype(np.float32)
                        mdiff = float(np.mean(np.abs(ms - prev_m))) if prev_m is not None else np.nan
                        ediff = float(np.mean(np.abs(es - prev_e))) if prev_e is not None else np.nan
                        prev_m, prev_e = ms, es
                        row = {
                            "valid": True, "open": opening, "width": width, "lips": lips.astype(np.float32),
                            "mouth_sharp": _sharp(mc), "eye_sharp": _sharp(ec),
                            "mouth_diff": mdiff, "eye_diff": ediff,
                            "box": [int(v) for v in mbox], "iod": iod,
                        }
            if not row["valid"]:
                prev_m = prev_e = None
            rows.append(row)
            i += 1
            if progress and i % 10 == 0:
                progress(min(i / total, 1.0))
    finally:
        cap.release()
        lmk.close()

    n = len(rows)
    nan = np.full(n, np.nan)
    keys = ("open", "width", "mouth_sharp", "eye_sharp", "mouth_diff", "eye_diff", "iod")
    out = {k: nan.copy() for k in keys}
    out["valid"] = np.array([r["valid"] for r in rows], dtype=bool)
    out["lips"] = np.full((n, len(LIPS), 2), np.nan, dtype=np.float32)
    out["box"] = [None] * n
    for j, r in enumerate(rows):
        if r["valid"]:
            for k in keys:
                out[k][j] = r[k]
            out["lips"][j] = r["lips"]
            out["box"][j] = r["box"]
    out["fps"] = fps
    out["n"] = n
    return out
