"""The scorer must separate a natural talking mouth from dubbed and generated ones."""

import numpy as np
import pytest

from app import analysis

FPS = 25
N = FPS * 40


def _speech(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FPS
    talk = np.sin(2 * np.pi * t / 7) > -0.3
    syl = np.clip(np.sin(2 * np.pi * 4 * t + rng.normal(0, 0.5, N).cumsum() * 0.05), 0, None)
    loud = syl * talk
    env = 20 * np.log10(loud * 0.5 + 1e-3) + rng.normal(0, 1, N)
    return t, loud, env, talk.copy()


def _track(opening, flicker=1.0, blur=1.0, jitter=0.0, seed=1):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (40, 2)) * 0.1
    shape = np.linspace(-1, 1, 40)[:, None] * np.array([0, 1])
    lips = (base[None] + opening[:, None, None] * shape[None]
            + rng.normal(0, 0.002 + jitter, (N, 40, 2))).astype(np.float32)
    return {
        "n": N, "fps": FPS, "valid": np.ones(N, bool), "open": opening, "width": np.ones(N),
        "lips": lips, "iod": np.full(N, 100.0),
        "mouth_sharp": 80 * blur + rng.normal(0, 5, N), "eye_sharp": 100 + rng.normal(0, 5, N),
        "mouth_diff": np.abs(rng.normal(2 * flicker, 0.3, N)), "eye_diff": np.abs(rng.normal(2, 0.3, N)),
        "box": [None] * N,
    }


@pytest.fixture(scope="module")
def speech():
    return _speech()


def _real_open(loud):
    rng = np.random.default_rng(3)
    # mouth leads the sound by ~120 ms, smooth movement
    return np.convolve(np.roll(loud, -3) * 0.3, np.ones(3) / 3, "same") + 0.02 + rng.normal(0, 0.002, N)


def test_real_video_scores_low(speech):
    t, loud, env, talk = speech
    r = analysis.analyze(_track(_real_open(loud)), env.copy(), talk.copy(), FPS)
    assert r["verdict"] == "Likely authentic"
    assert r["score"] < 35
    sync = next(s for s in r["signals"] if s["key"] == "sync")
    assert sync["value"] > 0.5
    assert 0 <= r["stats"]["global_lag_ms"] <= 240


def test_dubbed_video_scores_high(speech):
    t, loud, env, talk = speech
    rng = np.random.default_rng(5)
    fake = (np.clip(np.sin(2 * np.pi * 3.3 * t + 1) * 0.15, 0, None) * (np.sin(2 * np.pi * t / 5) > 0)
            + 0.02 + rng.normal(0, 0.01, N))
    r = analysis.analyze(_track(fake), env.copy(), talk.copy(), FPS)
    assert r["verdict"] == "Likely manipulated"
    assert any(s["suspicion"] and s["suspicion"] > 0.6 for s in r["segments"])


def test_generated_mouth_scores_high(speech):
    t, loud, env, talk = speech
    r = analysis.analyze(_track(_real_open(loud), flicker=3.5, blur=0.15, jitter=0.02),
                         env.copy(), talk.copy(), FPS)
    assert r["verdict"] == "Likely manipulated"
    keys = {s["key"]: s for s in r["signals"]}
    assert keys["blur"]["suspicion"] == 1.0
    assert keys["flicker"]["suspicion"] == 1.0


def test_no_audio_skips_sync_checks(speech):
    t, loud, env, talk = speech
    r = analysis.analyze(_track(_real_open(loud)), None, None, FPS)
    keys = {s["key"]: s for s in r["signals"]}
    assert not keys["sync"]["available"]
    assert not keys["contrast"]["available"]
    assert any("no audio" in n for n in r["notes"])


def test_no_face_cannot_analyze(speech):
    t, loud, env, talk = speech
    tr = _track(_real_open(loud))
    tr["valid"][:] = False
    r = analysis.analyze(tr, env.copy(), talk.copy(), FPS)
    assert r["score"] is None
    assert r["verdict"] == "Cannot analyze"


def test_ramp_handles_both_directions():
    assert analysis._ramp(0.35, 0.35, 0.05) == 0.0
    assert analysis._ramp(0.05, 0.35, 0.05) == 1.0
    assert analysis._ramp(2.0, 1.6, 3.2) == pytest.approx(0.25)
    assert analysis._ramp(float("nan"), 0, 1) is None


def test_note_when_several_people_are_visible(speech):
    t, loud, env, talk = speech
    tr = _track(_real_open(loud))
    tr["multi_face_frac"], tr["max_faces"] = 0.6, 2
    r = analysis.analyze(tr, env.copy(), talk.copy(), FPS)
    assert any("Several people" in n for n in r["notes"])
    assert r["stats"]["max_faces"] == 2


def _two_people(listener_open, speaker_open, listener_frames):
    """Person 0 talks; in `listener_frames` only person 1 is in view."""
    tr = _track(speaker_open)
    tr["speaker"] = np.zeros(N, dtype=int)
    tr["speaker"][listener_frames] = 1
    tr["open"] = speaker_open.copy()
    tr["open"][listener_frames] = listener_open[listener_frames]
    return tr


def test_listener_is_not_judged_and_is_reported(speech):
    t, loud, env, talk = speech
    rng = np.random.default_rng(9)
    still = 0.02 + rng.normal(0, 0.0005, N)          # a listener's mouth barely moves
    sl = slice(5 * FPS, 10 * FPS)
    tr = _two_people(still, _real_open(loud), sl)
    r = analysis.analyze(tr, env.copy(), talk.copy(), FPS)
    hid = r["speaker_hidden"]
    assert hid and hid[0]["start"] < 7 and hid[0]["end"] > 8
    assert r["_listener"][sl].mean() > 0.5
    assert not any(g["start"] >= 5 and g["end"] <= 10 and g["suspicion"] > 0.6 for g in r["segments"])
    assert any("could not be seen" in n for n in r["notes"])


def test_single_person_with_still_mouth_is_not_excused(speech):
    # a dub where the only person never moves their mouth must still be judged (and flagged)
    t, loud, env, talk = speech
    rng = np.random.default_rng(10)
    still = 0.02 + rng.normal(0, 0.0005, N)
    tr = _track(still)
    tr["speaker"] = np.zeros(N, dtype=int)
    r = analysis.analyze(tr, env.copy(), talk.copy(), FPS)
    assert r["speaker_hidden"] == [] and not r["_listener"].any()
    assert r["verdict"] == "Likely manipulated"
