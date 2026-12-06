"""Speech envelope extraction, sampled at the video frame rate."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt


def load_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.abs(x).max()
    if peak > 0:
        x /= peak
    return sr, x


def speech_envelope(path, fps, n_frames):
    """Return (log-energy envelope in the speech band, boolean speech mask), one value per video frame."""
    sr, x = load_wav(path)
    hi = min(3400, sr / 2 - 100)
    sos = butter(4, [300, hi], btype="band", fs=sr, output="sos")
    y = sosfiltfilt(sos, x)

    hop = sr / fps
    rms = np.zeros(n_frames)
    for i in range(n_frames):
        a, b = int(i * hop), int((i + 1) * hop)
        seg = y[a:b]
        rms[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0.0
    db = 20 * np.log10(rms + 1e-6)

    # Speech = clearly above the noise floor and not far below the loudest parts.
    floor = np.percentile(db, 10)
    loud = np.percentile(db, 98)
    thr = max(floor + 10, loud - 35)
    speech = db > thr
    # close tiny gaps / drop tiny blips (~120 ms)
    k = 3
    sp = np.convolve(speech.astype(float), np.ones(k) / k, mode="same")
    speech = sp > 0.5

    env = np.convolve(db, np.ones(3) / 3, mode="same")
    return env, speech
