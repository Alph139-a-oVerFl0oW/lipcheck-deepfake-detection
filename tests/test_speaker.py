"""With several faces in view, LipCheck must follow the person who is talking."""

import subprocess

import numpy as np
import pytest

from app import downloader, face

W, H, FPS = 640, 360, 25


def _face(cx, cy, opening, rng, scale=1.0):
    """A synthetic 468-point face centred at (cx, cy) with a given mouth opening (pixels)."""
    pts = np.tile([cx, cy], (468, 1)).astype(np.float32) + rng.normal(0, 6 * scale, (468, 2))
    e = 40 * scale
    for k in face.EYE_REGION:
        pts[k] = [cx + rng.uniform(-50, 50) * scale, cy - 30 * scale + rng.uniform(-12, 8) * scale]
    # outer eye corners last (they are also part of EYE_REGION); tiny jitter like a real detector
    pts[face.LEFT_EYE_OUT] = [cx - e + rng.normal(0, 0.5), cy - 30 * scale + rng.normal(0, 0.5)]
    pts[face.RIGHT_EYE_OUT] = [cx + e + rng.normal(0, 0.5), cy - 30 * scale + rng.normal(0, 0.5)]
    my = cy + 40 * scale
    for j, k in enumerate(face.OUTER_LIPS):
        a = 2 * np.pi * j / 20
        pts[k] = [cx + 30 * scale * np.cos(a), my + (12 * scale + opening / 2) * np.sin(a)]
    for j, k in enumerate(face.INNER_LIPS):
        a = 2 * np.pi * j / 20
        pts[k] = [cx + 22 * scale * np.cos(a), my + (opening / 2) * np.sin(a)]
    pts[13], pts[14] = [cx, my - opening / 2], [cx, my + opening / 2]
    pts[61], pts[291] = [cx - 30 * scale, my], [cx + 30 * scale, my]
    return pts


def _talking(t):
    return 4 + 14 * abs(np.sin(2 * np.pi * 3 * t))   # mouth opening and closing ~6 times a second


def _still(t):
    return 3.0


def _make_landmarker(schedule):
    """schedule(t) -> list of (cx, cy, mouth_fn) for the faces visible at time t."""
    class Fake:
        mode = "fake"

        def __init__(self, models_dir):
            self.rng = np.random.default_rng(0)

        def detect_all(self, rgb, ts_ms):
            t = ts_ms / 1000
            faces = [_face(cx, cy, fn(t), self.rng) for cx, cy, fn in schedule(t)]
            self.rng.shuffle(faces)          # the detector gives faces in no particular order
            return faces

        def close(self):
            pass
    return Fake


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "clip.mp4"
    subprocess.run([downloader.ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", f"testsrc=size={W}x{H}:rate={FPS}", "-t", "6", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", str(p)], check=True)
    return str(p)


def _box_x(out):
    xs = [(b[0] + b[2]) / 2 for b in out["box"] if b is not None]
    return np.array(xs)


def test_follows_the_talking_person_not_the_listener(video, monkeypatch):
    # listener on the right (bigger, frontal), speaker on the left
    monkeypatch.setattr(face, "Landmarker", _make_landmarker(lambda t: [(170, 150, _talking), (470, 150, _still)]))
    out = face.track_mouth(video, "models")
    xs = _box_x(out)
    assert len(xs) > 100
    assert np.mean(xs < W / 2) > 0.9          # box is on the speaker (left) almost all the time
    assert out["max_faces"] == 2 and out["multi_face_frac"] > 0.9


def test_switches_when_the_other_person_starts_talking(video, monkeypatch):
    def sched(t):
        left = _talking if t < 3 else _still
        right = _still if t < 3 else _talking
        return [(170, 150, left), (470, 150, right)]
    monkeypatch.setattr(face, "Landmarker", _make_landmarker(sched))
    out = face.track_mouth(video, "models")
    centres = np.array([np.nan if b is None else (b[0] + b[2]) / 2 for b in out["box"]])
    first, last = centres[10:60], centres[-50:]
    assert np.nanmean(first < W / 2) > 0.9
    assert np.nanmean(last > W / 2) > 0.9


def test_single_face_is_always_used(video, monkeypatch):
    monkeypatch.setattr(face, "Landmarker", _make_landmarker(lambda t: [(320, 150, _still)]))
    out = face.track_mouth(video, "models")
    assert out["valid"].mean() > 0.95 and out["max_faces"] == 1


def test_identity_kept_when_faces_arrive_shuffled(video, monkeypatch):
    monkeypatch.setattr(face, "Landmarker", _make_landmarker(lambda t: [(170, 150, _talking), (470, 150, _still)]))
    out = face.track_mouth(video, "models")
    ids = out["speaker"][out["speaker"] >= 0]
    # the chosen person should hardly ever change identity
    assert np.sum(ids[1:] != ids[:-1]) <= 2
