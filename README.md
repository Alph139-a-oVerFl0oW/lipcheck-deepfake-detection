# LipCheck — deepfake mouth-movement detector

[![CI/CD](https://github.com/Alph139-a-oVerFl0oW/lipcheck-deepfake-detection/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Alph139-a-oVerFl0oW/lipcheck-deepfake-detection/actions/workflows/ci-cd.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![MediaPipe](https://img.shields.io/badge/vision-MediaPipe-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**LipCheck checks whether the mouth in a video really belongs to the voice.**
Paste a **YouTube** or **Facebook** link (or upload a video file). LipCheck downloads the video,
tracks the speaker's lips in every frame, compares the movement with the sound, and tells you,
in plain language, whether the mouth looks natural or manipulated. It also shows **where** in the
video the edits seem to be.

It is aimed at lip-sync deepfakes: videos where someone's words were replaced (dubbed or
swapped audio, voice cloning) and the mouth was re-animated with tools like Wav2Lip.

## Features

- 🔗 **Paste a link**: YouTube, Facebook videos and reels, or upload any video file
- 👄 **Frame-by-frame lip tracking** with MediaPipe's 468-point face mesh
- 🎚️ **Six independent signals**: lip-sync with the voice, out-of-sync stretches, speech vs. silence
  movement, mouth blur, mouth texture flicker and lip-shape jitter
- 🚦 **One clear verdict**: a 0–100 suspicion score: *Likely authentic*, *Inconclusive* or *Likely manipulated*
- 📍 **Where it was edited**: exact time ranges (e.g. `0:12 – 0:16`) and zoomed key frames, click to jump in the video
- 📈 **Mouth vs. voice chart** that shows sync and out-of-sync moments at a glance
- 📖 **Built-in guide for non-technical users** that explains every signal and when it means "fake" (can be hidden)
- 📄 **PDF report download** to keep a record of the result and the edited time ranges
- 🐳 **Docker + CI/CD**: tested on every push, deployable for free

## Who it's for

Journalists, fact-checkers, teachers, moderators and anyone who wants a second opinion on a
suspicious clip of a person speaking. No technical knowledge is needed to read the results.

> ⚠️ LipCheck is a **screening tool**, not proof. It uses hand-tuned measurements, not a model
> trained on a labelled deepfake dataset. See [Limits](#limits--read-before-trusting-a-result).

## Run it

**Windows:** double-click `run.bat`. It creates a virtual environment, installs everything and
opens http://127.0.0.1:8000.

**Manual:**
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

Use **Python 3.10 – 3.12** (MediaPipe may not have wheels for the newest Python yet).
YouTube downloads also need the **Deno** JavaScript runtime: `winget install DenoLand.Deno` (Windows)
or see https://deno.com. Facebook links and file uploads work without it.
ffmpeg is bundled through `imageio-ffmpeg`, so you don't need to install it separately.
On first analysis the MediaPipe face model (~4 MB) is downloaded into `models/`.

## How it works

```
link ──► yt-dlp download ──► ffmpeg: 25 fps, ≤720p, 16 kHz mono audio
                                   │
              ┌────────────────────┴────────────────────┐
     MediaPipe face landmarks (468 pts)           speech-band energy envelope
     per frame: mouth opening, lip shape,         (300–3400 Hz) + speech mask
     mouth/eye crops                                    │
              └────────────────────┬────────────────────┘
                                   ▼
                     6 signals ──► weighted score 0–100 ──► verdict
```

| Signal | What it measures | Why fakes fail it |
|---|---|---|
| Lip-sync with audio | Correlation between mouth opening and voice loudness, across ±400 ms offsets | Swapped/dubbed audio doesn't drive the mouth; offsets outside the natural 0–240 ms lead are suspicious |
| Out-of-sync segments | Same check in 2.5 s windows | Partial edits break sync only in some stretches |
| Speech vs silence movement | Mouth motion while talking ÷ during pauses | A mouth that moves the same in silence isn't driven by this voice |
| Mouth sharpness vs eyes | Laplacian sharpness of mouth crop ÷ eye crop at the same scale | Lip-sync generators paste a low-res (often 96×96) mouth |
| Mouth texture flicker | Pixel change in the mouth while lips are still ÷ eye region | Generated mouths are redrawn each frame and shimmer |
| Lip shape jitter | High-frequency wobble of the pose-normalised lip outline | Frame-wise generation lacks temporal smoothness |

Score < 35 → *Likely authentic*, 35–60 → *Inconclusive*, > 60 → *Likely manipulated*.
The page shows the mouth-vs-voice chart, out-of-sync windows, and zoomed key frames you can click to jump in the video.

## Limits — read before trusting a result

* Thresholds are **hand-tuned heuristics**, not learned from a labelled dataset. Calibrate them on
  your own real/fake examples (see `app/analysis.py`, every threshold is in a `_ramp(...)` call).
* A voice from someone off-screen (narrator, interviewer) looks like bad sync.
* Very good modern lip-sync models can keep sync high; the blur/flicker/jitter signals help there,
  but heavy compression, beards, masks or low light distort them.
* Best results: one face, talking to camera, at least 10 seconds of speech.

### Upgrading to a trained model
For higher accuracy, plug a trained detector into `pipeline.run_job` after `face.track_mouth`, e.g.
[LipForensics](https://github.com/ahaliassos/LipForensics) (mouth-crop classifier) or a
[SyncNet](https://github.com/joonson/syncnet_python) confidence score, and add its output as another
signal in `analysis.analyze`.

## Facebook notes

Public Facebook videos and reels work directly. For videos that need a login, start the server with
your browser's cookies:
```bat
set COOKIES_FROM_BROWSER=firefox
run.bat
```
(or export a `cookies.txt` and `set COOKIES_FILE=C:\path\cookies.txt`). Chrome locks its cookie file
while open, so Firefox or a cookies.txt export is more reliable on Windows.
If downloads suddenly fail, update the downloader: `pip install -U yt-dlp`.

## Deploy for free (frontend + backend)

| Part | Where | Cost | Notes |
|---|---|---|---|
| Frontend (web page) | **Vercel** (Hobby), deployed by GitHub Actions | $0 | static page, always on, global CDN |
| Backend (API) | **Render** free web service, from `Dockerfile` / `render.yaml` | $0, no card | 512 MB RAM, 0.1 CPU; sleeps after 15 min idle (~1 min to wake) |

The backend also serves the page itself, so `https://<your-service>.onrender.com` works on its own as a backup.

### One-time setup
**1. Backend on Render**
1. Sign in at https://render.com with GitHub → **New → Blueprint** → pick this repository.
2. Render reads `render.yaml` and creates `lipcheck-api`. Wait for the first deploy and copy its URL,
   e.g. `https://lipcheck-api.onrender.com`.

**2. Frontend on Vercel**
1. Sign in at https://vercel.com with GitHub → **Add New → Project** → import this repository → **Deploy**.
   (`vercel.json` already sets the build. This first deploy only creates the project; afterwards
   GitHub Actions does the deploys, so they only happen when the tests pass.)
2. Vercel → **Account Settings → Tokens** → create a token.
3. Vercel → your project → **Settings → General**: copy the **Project ID**. Your **Team/Org ID** is under
   **Team Settings → General** (for a personal account: **Account Settings → General → Vercel ID**).

**3. Connect them in GitHub** (repository → **Settings → Secrets and variables → Actions**)
| Kind | Name | Value |
|---|---|---|
| Secret | `VERCEL_TOKEN` | the token from step 2.2 |
| Secret | `VERCEL_ORG_ID` | the Team/Org ID |
| Secret | `VERCEL_PROJECT_ID` | the Project ID |
| Variable | `BACKEND_URL` | the Render URL, e.g. `https://lipcheck-api.onrender.com` |

Then re-run the workflow (**Actions → CI/CD → Run workflow**). The page goes live at `https://<project>.vercel.app`.
Optional: on Render set `ALLOWED_ORIGINS=https://<project>.vercel.app` so only your page can call the API.

### CI/CD pipeline (`.github/workflows/ci-cd.yml`)
```
push / pull request
   │
   ├─ 1. Lint & unit tests      ruff + pytest (scoring, audio, ffmpeg, API)
   ├─ 2. Docker build & smoke    builds the image, starts it, runs the full pipeline inside it
   │
   └─ on main, if all green:
        ├─ 3. Frontend → Vercel  (Vercel CLI: pull → build → deploy --prod)
        ├─ 4. Backend  → Render deploys automatically (autoDeployTrigger: checksPass)
        └─ 5. Check the live backend answers /healthz
```
Pull requests only run steps 1–2. A failing test blocks both deploys.

### Limits of the free cloud version
* **YouTube often blocks cloud servers** ("Sign in to confirm you're not a bot"). Facebook links and
  uploads usually work. Workarounds: upload the file, run locally, add a `cookies.txt` as a Render
  *Secret File* and set `COOKIES_FILE=/etc/secrets/cookies.txt`, or set `PROXY_URL`.
* The free server is slow (0.1 CPU): a 4-minute clip can take a long time. Cloud limits are set in
  `render.yaml` (`MAX_SECONDS_LIMIT=240`, `MAX_HEIGHT=480`, `MAX_UPLOAD_MB=100`).
* Reports are kept for 1 hour, and are lost when the free server restarts. Download the PDF.
* Storage: each analysis gets a folder `jobs/<id>/` on the server. The downloaded or uploaded
  original and the temporary audio are deleted as soon as they have been converted/analysed; only the
  small 480p playback copy, 3 key-frame pictures and the report data stay, for 1 hour. A background
  cleaner removes expired folders every 10 minutes, and new jobs are refused politely if disk space
  runs low. `/healthz` shows the free disk space and the number of running jobs.

### Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `MAX_SECONDS_LIMIT` | 300 | longest part of a video that can be analyzed |
| `MAX_HEIGHT` | 720 | video resolution used for analysis |
| `MAX_UPLOAD_MB` | 500 | largest file upload |
| `JOB_TTL_SECONDS` | 86400 | how long reports are kept |
| `CLEANUP_INTERVAL_SECONDS` | 600 | how often expired reports are deleted in the background |
| `MIN_FREE_DISK_MB` | 500 | below this free disk space, new videos get a friendly "server busy" message |
| `ALLOWED_ORIGINS` | `*` | sites allowed to call the API |
| `COOKIES_FILE` / `COOKIES_FROM_BROWSER` | – | signed-in downloads |
| `PROXY_URL` | – | proxy for downloads |
| `WORKERS` | 1 | videos analyzed at the same time |

## Development
```bash
pip install -r requirements-dev.txt
ruff check .
pytest
docker build -t lipcheck . && docker run -p 8000:8000 lipcheck
```

## API

* `POST /api/analyze` `{"url": "...", "max_seconds": 60}` → `{"job_id": "..."}`
* `POST /api/analyze-file` (multipart `file`, `max_seconds`)
* `GET /api/jobs/{id}` → status, progress, and `result` when done
* `GET /api/jobs/{id}/video`, `GET /api/jobs/{id}/frames/{name}`
* `GET /api/config`, `GET /healthz`

## Project layout
```
app/main.py        FastAPI server + job queue
app/pipeline.py    download → normalize → track → analyze → key frames
app/downloader.py  yt-dlp + ffmpeg
app/face.py        MediaPipe lip tracking and per-frame mouth measurements
app/audio.py       speech envelope
app/analysis.py    the six signals and the final score
app/static/        web page (+ config.js with the backend address)
app/smoke_test.py  end-to-end check used inside the Docker image
tests/             pytest suite
Dockerfile         backend image
render.yaml        Render Blueprint (free backend)
vercel.json        Vercel config (free frontend) + scripts/vercel-build.sh
.github/workflows/ci-cd.yml   CI/CD pipeline
```

## License

Released under the [MIT License](LICENSE).
