"""Audio envelope, URL checks and ffmpeg normalisation."""

import os
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from app import audio, downloader


def test_speech_envelope_finds_speech(tmp_path):
    sr, fps, secs = 16000, 25, 6
    t = np.arange(sr * secs) / sr
    on = (t % 2) < 1  # 1 s "speech", 1 s silence
    x = np.sin(2 * np.pi * 800 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) * on
    x += np.random.default_rng(0).normal(0, 0.002, len(t))
    p = tmp_path / "a.wav"
    wavfile.write(p, sr, (x * 20000).astype(np.int16))

    env, speech = audio.speech_envelope(str(p), fps, fps * secs)
    assert len(env) == len(speech) == fps * secs
    frame_on = on[:: sr // fps][: fps * secs]
    agreement = np.mean(speech == frame_on)
    assert agreement > 0.85


@pytest.mark.parametrize("url,ok", [
    ("https://www.youtube.com/watch?v=abc", True),
    ("https://youtu.be/abc", True),
    ("https://m.facebook.com/watch/?v=1", True),
    ("https://www.facebook.com/user/videos/123", True),
    ("https://fb.watch/xyz/", True),
    ("https://example.com/video.mp4", False),
    ("https://youtube.com.evil.com/watch", False),
    ("ftp://youtube.com/x", False),
])
def test_supported_urls(url, ok):
    assert downloader.is_supported_url(url) is ok


def test_normalize_makes_25fps_video_and_wav(tmp_path):
    ff = downloader.ffmpeg_exe()
    src = tmp_path / "src.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
                    "-f", "lavfi", "-i", "sine=f=300:sample_rate=44100", "-t", "4",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(src)], check=True)
    out = downloader.normalize(str(src), str(tmp_path), max_seconds=3)
    assert os.path.exists(out["video"]) and out["audio"]
    sr, x = wavfile.read(out["audio"])
    assert sr == 16000 and x.ndim == 1
    assert 2.8 < len(x) / sr < 3.2

    import cv2
    cap = cv2.VideoCapture(out["video"])
    assert round(cap.get(cv2.CAP_PROP_FPS)) == 25
    cap.release()
