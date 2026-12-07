"""Turn per-frame mouth + audio measurements into deepfake-suspicion signals.

Every signal produces a suspicion value in [0, 1] (0 = looks natural, 1 = looks manipulated).
The thresholds are hand-set heuristics, not values learned from a labelled dataset; treat the
final score as a screening aid, not proof.
"""

import numpy as np
from scipy.signal import savgol_filter


def _mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _ramp(x, good, bad):
    """0 at `good`, 1 at `bad`, linear in between (works for either direction)."""
    if x is None or not np.isfinite(x):
        return None
    t = (x - good) / (bad - good)
    return float(np.clip(t, 0.0, 1.0))


def _fill(x, valid):
    """Linear interpolation over missing frames (short gaps only matter for correlation)."""
    x = x.copy()
    idx = np.arange(len(x))
    ok = valid & np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def _detrend(x, win):
    k = np.ones(win) / win
    pad = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return x - np.convolve(pad, k, mode="valid")


def _pearson(a, b):
    if len(a) < 10:
        return np.nan
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def lagged_corr(v, a, mask, lags):
    """Correlation of video signal v[t] with audio a[t+lag]. Positive lag = audio comes after video."""
    n = len(v)
    out = []
    for lag in lags:
        if lag >= 0:
            vv, aa, m = v[: n - lag], a[lag:], mask[: n - lag] & mask[lag:]
        else:
            vv, aa, m = v[-lag:], a[: n + lag], mask[-lag:] & mask[: n + lag]
        out.append(_pearson(vv[m], aa[m]) if m.sum() >= 10 else np.nan)
    return np.array(out)


def find_listeners(track, speech, fps):
    """Frames where the only face we could track is clearly *listening*, not talking.

    A person counts as a listener when, during speech, their mouth barely moves (under a quarter
    of the movement of the person seen talking most in this video). That only happens when someone
    else is the speaker but is turned away or off-screen, so these frames say nothing about whether
    the speaker's mouth matches the voice. Needs at least two people in the video, so a single
    speaker with a frozen or dubbed mouth is never excused.
    """
    n = track["n"]
    ids = track.get("speaker")
    out = np.zeros(n, dtype=bool)
    if ids is None or speech is None or n < 2:
        return out
    ids = np.asarray(ids)[:n]
    op = np.asarray(track["open"], dtype=float)[:n]
    d = np.abs(np.diff(op, prepend=np.nan))
    same = np.r_[False, ids[1:] == ids[:-1]] & (ids >= 0)
    ok = same & np.isfinite(d) & speech[:n] & track["valid"][:n]
    moves = {}
    for i in np.unique(ids[ids >= 0]):
        m = ok & (ids == i)
        if m.sum() >= fps:  # at least ~1 s of speech while this person is in view
            moves[int(i)] = float(np.mean(d[m]))
    if len(moves) < 2:
        return out
    ref_id = max(moves, key=moves.get)
    ref = moves[ref_id]
    if ref < 0.008:  # nobody is clearly seen talking: can't tell speaker from listener
        return out
    listeners = [i for i, v in moves.items() if i != ref_id and v < 0.25 * ref]
    if listeners:
        out = np.isin(ids, listeners) & track["valid"][:n]
    return out


def _runs(mask, fps, min_len_s=1.0, gap_s=0.5):
    """Merge True-runs of a mask into [start, end] second ranges."""
    out, start, last = [], None, None
    for i, v in enumerate(mask):
        if v:
            if start is None or (i - last) > gap_s * fps:
                if start is not None and (last - start + 1) >= min_len_s * fps:
                    out.append({"start": round(start / fps, 2), "end": round((last + 1) / fps, 2)})
                start = i
            last = i
    if start is not None and (last - start + 1) >= min_len_s * fps:
        out.append({"start": round(start / fps, 2), "end": round((last + 1) / fps, 2)})
    return out


def analyze(track, env, speech, fps):
    n = track["n"]
    has_audio = env is not None
    face_cov = float(track["valid"].mean()) if n else 0.0
    listener = find_listeners(track, None if speech is None else speech[:n], fps) if has_audio \
        else np.zeros(n, dtype=bool)
    # frames that show the actual speaker; a listener's mouth is no evidence either way
    valid = track["valid"] & ~listener
    duration = n / fps
    signals, notes = [], []

    def add(key, name, value, display, susp, weight, explain):
        signals.append({
            "key": key, "name": name, "value": value, "display": display,
            "suspicion": susp, "weight": weight, "available": susp is not None, "explain": explain,
        })

    opening = _fill(track["open"], valid)
    if has_audio:
        env = env[:n]
        speech = speech[:n]
        speech_frac = float((speech & valid).sum() / max(valid.sum(), 1))
    else:
        speech_frac = 0.0
        notes.append("The video has no audio track, so lip-sync checks were skipped.")

    sync_ok = has_audio and speech_frac >= 0.15 and valid.sum() >= 3 * fps
    global_lag = 0
    best_corr = None

    # ---- 1. Audio-visual synchrony --------------------------------------------------
    if sync_ok:
        w = int(fps * 2) | 1
        v = _detrend(opening, w)
        a = _detrend(env, w)
        lags = np.arange(-10, 11)  # +-400 ms
        cc = lagged_corr(v, a, valid, lags)
        if np.isfinite(cc).any():
            k = int(np.nanargmax(cc))
            best_corr, global_lag = float(cc[k]), int(lags[k])
            c0 = float(cc[list(lags).index(0)])
            corr_s = _ramp(best_corr, 0.35, 0.05)
            # Natural speech: mouth leads sound by ~0..240 ms. Outside that is suspicious.
            off = 0 if -2 <= global_lag <= 6 else min(abs(global_lag + 2), abs(global_lag - 6))
            off_s = _ramp(off, 0, 4)
            susp = 1 - (1 - corr_s) * (1 - off_s)
            add("sync", "Lip-sync with audio",
                round(best_corr, 3), f"r = {best_corr:.2f} at {global_lag * 1000 / fps:+.0f} ms",
                susp, 0.30,
                "How closely mouth opening follows the loudness of the speech. Real talking heads "
                "usually correlate clearly (r > 0.35) with the mouth moving slightly before the sound. "
                "Dubbed or audio-swapped videos correlate weakly or with a large offset.")
            signals[-1]["lag_curve"] = {"lags_ms": [int(lag * 1000 / fps) for lag in lags],
                                        "r": [None if not np.isfinite(x) else round(float(x), 3) for x in cc]}
            signals[-1]["r_at_zero"] = None if not np.isfinite(c0) else round(c0, 3)
    else:
        add("sync", "Lip-sync with audio", None, "not enough speech", None, 0.30,
            "Needs at least a few seconds of speech while a face is visible.")

    # ---- 2. Local (windowed) synchrony -> suspicious segments ------------------------
    segments = []
    if sync_ok:
        w = int(fps * 2) | 1
        v = _detrend(opening, w)
        a = _detrend(env, w)
        win, step = int(2.5 * fps), int(0.5 * fps)
        lags = np.arange(global_lag - 3, global_lag + 4)
        for s in range(0, max(n - win, 0) + 1, step):
            e = s + win
            m = valid[s:e]
            sp = speech[s:e]
            if m.mean() < 0.7 or (sp & m).mean() < 0.3:
                continue
            cc = lagged_corr(v[s:e], a[s:e], m, lags)
            r = float(np.nanmax(cc)) if np.isfinite(cc).any() else np.nan
            if np.isfinite(r):
                segments.append({"start": round(s / fps, 2), "end": round(e / fps, 2), "r": round(r, 3),
                                 "suspicion": _ramp(r, 0.3, 0.0)})
        if len(segments) >= 3:
            bad = np.mean([sg["r"] < 0.1 for sg in segments])
            add("local_sync", "Out-of-sync segments", round(float(bad), 3),
                f"{bad * 100:.0f}% of speech windows", _ramp(bad, 0.15, 0.6), 0.15,
                "The video is checked in 2.5-second windows. A real speaker stays in sync throughout; "
                "partially edited videos often have stretches where the mouth stops matching the words.")
        else:
            add("local_sync", "Out-of-sync segments", None, "too little speech", None, 0.15,
                "Needs several seconds of continuous speech.")
    else:
        add("local_sync", "Out-of-sync segments", None, "not enough speech", None, 0.15,
            "Needs several seconds of continuous speech.")

    # ---- 3. Mouth moves more during speech than in silence ---------------------------
    dopen = np.abs(np.diff(opening, prepend=opening[0]))
    if has_audio:
        sp_m = speech & valid
        si_m = (~speech) & valid
        if sp_m.sum() >= 2 * fps and si_m.sum() >= 2 * fps:
            ratio = float(np.mean(dopen[sp_m]) / (np.mean(dopen[si_m]) + 1e-6))
            add("contrast", "Speech vs silence movement", round(ratio, 3), f"{ratio:.2f}x",
                _ramp(ratio, 1.6, 1.0), 0.15,
                "A real speaker's mouth moves noticeably more while sound is heard than during pauses "
                "(typically 1.6x or more). When the mouth moves the same either way, the video and "
                "the voice may not belong together.")
        else:
            add("contrast", "Speech vs silence movement", None, "needs speech and pauses", None, 0.15,
                "Needs both speech and pauses while the face is visible.")
    else:
        add("contrast", "Speech vs silence movement", None, "no audio", None, 0.15, "Needs audio.")

    # ---- 4. Mouth blur relative to eyes ---------------------------------------------
    ms, es = track["mouth_sharp"], track["eye_sharp"]
    okb = valid & np.isfinite(ms) & np.isfinite(es) & (es > 1)
    if okb.sum() >= fps:
        ratio = float(np.median(ms[okb] / es[okb]))
        add("blur", "Mouth sharpness vs eyes", round(ratio, 3), f"{ratio:.2f}",
            _ramp(np.log(max(ratio, 1e-3)), np.log(0.55), np.log(0.18)), 0.15,
            "Lip-sync generators (e.g. Wav2Lip) paint a low-resolution mouth onto the face, so the "
            "mouth looks softer than the eyes. Values well below 0.5 are suspicious, though heavy "
            "compression or a beard can also lower it.")
    else:
        add("blur", "Mouth sharpness vs eyes", None, "face too small", None, 0.15, "Needs a visible face.")

    # ---- 5. Texture flicker in the mouth while lips are still -----------------------
    md, ed = track["mouth_diff"], track["eye_diff"]
    okf = valid & np.isfinite(md) & np.isfinite(ed)
    if okf.sum() >= 2 * fps:
        still = okf & (dopen <= np.nanpercentile(dopen[okf], 40))
        if still.sum() >= fps:
            ratio = float(np.median(md[still]) / (np.median(ed[still]) + 1e-3))
            add("flicker", "Mouth texture flicker", round(ratio, 3), f"{ratio:.2f}x eyes",
                _ramp(ratio, 1.6, 3.2), 0.15,
                "When the lips are nearly still, the mouth pixels should change about as little as "
                "the eye area. Generated mouths are redrawn every frame and tend to shimmer.")
        else:
            add("flicker", "Mouth texture flicker", None, "n/a", None, 0.15, "Needs still moments.")
    else:
        add("flicker", "Mouth texture flicker", None, "face too small", None, 0.15, "Needs a visible face.")

    # ---- 6. Landmark jitter ---------------------------------------------------------
    lips = track["lips"]
    runs, cur = [], []
    for j in range(n):
        if valid[j]:
            cur.append(j)
        else:
            if len(cur) >= 9:
                runs.append(cur)
            cur = []
    if len(cur) >= 9:
        runs.append(cur)
    hf, cnt = 0.0, 0
    for r in runs:
        seg = lips[r].reshape(len(r), -1).astype(np.float64)
        smooth = savgol_filter(seg, 7, 2, axis=0)
        hf += float(np.sum((seg - smooth) ** 2))
        cnt += seg.size
    if cnt and sum(len(r) for r in runs) >= 2 * fps:
        # RMS frame-to-frame wobble, in units of the eye distance. Landmark-detector noise is
        # roughly constant in pixels, so the "normal" level is higher for small faces.
        jit = float(np.sqrt(hf / cnt))
        iod = float(np.nanmedian(track["iod"][valid])) if "iod" in track else 100.0
        good = max(0.006, 0.6 / max(iod, 1.0))
        add("jitter", "Lip shape jitter", round(jit, 4), f"{jit * 100:.2f}% of eye distance",
            _ramp(jit, good, good * 3), 0.10,
            "How much the lip outline trembles from frame to frame instead of moving smoothly. "
            "Frame-by-frame generated mouths tend to wobble.")
    else:
        add("jitter", "Lip shape jitter", None, "n/a", None, 0.10, "Needs continuous face tracking.")

    # ---- Combine -------------------------------------------------------------------
    av = [s for s in signals if s["available"]]
    if av:
        score = sum(s["suspicion"] * s["weight"] for s in av) / sum(s["weight"] for s in av)
        # a single very strong signal should not be averaged away completely
        score = max(score, 0.75 * max(s["suspicion"] for s in av))
    else:
        score = None

    used_w = sum(s["weight"] for s in av)
    conf = min(1.0, face_cov / 0.6) * min(1.0, duration / 10) * min(1.0, used_w / 0.8)
    if score is None:
        verdict = "Cannot analyze"
    elif score < 0.35:
        verdict = "Likely authentic"
    elif score < 0.6:
        verdict = "Inconclusive"
    else:
        verdict = "Likely manipulated"

    if has_audio and not sync_ok:
        notes.append("Too little clear speech was detected while the face was visible, so the lip-sync "
                     "checks were skipped and the score rests on visual signals only.")
    multi = float(track.get("multi_face_frac", 0.0))
    if multi >= 0.1:
        notes.append(f"Several people were visible in {multi * 100:.0f}% of the frames. LipCheck followed the "
                     "person whose mouth moved the most at each moment (most likely the speaker); "
                     "check the key-moment pictures to confirm it picked the right person.")
    if face_cov < 0.3:
        notes.append(f"A face was found in only {face_cov * 100:.0f}% of frames; results are less reliable.")
    if duration < 8:
        notes.append("The clip is very short; longer clips give more reliable results.")
    if sync_ok and best_corr is not None and best_corr < 0.1:
        notes.append("Very low lip-sync can also mean the voice belongs to someone off-screen "
                     "(narrator, interviewer) rather than the visible face.")

    hidden = _runs(listener & speech[:n], fps) if has_audio else []
    if hidden:
        when = ", ".join(f"{_mmss(h['start'])}–{_mmss(h['end'])}" for h in hidden[:4])
        notes.append(f"At {when} the person talking could not be seen (probably turned away or off-screen); "
                     "the only face in view was listening. Those moments were not judged; watch them yourself.")
    return {
        "_listener": listener,
        "speaker_hidden": hidden,
        "score": None if score is None else round(float(score) * 100, 1),
        "verdict": verdict,
        "confidence": round(float(conf), 2),
        "signals": signals,
        "segments": segments,
        "notes": notes,
        "stats": {"duration": round(duration, 2), "face_coverage": round(face_cov, 3),
                  "max_faces": int(track.get("max_faces", 1)), "multi_face_frac": round(multi, 3),
                  "speech_fraction": round(speech_frac, 3), "global_lag_ms": int(global_lag * 1000 / fps)},
    }
