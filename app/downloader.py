"""Download a video from YouTube / Facebook (or any yt-dlp supported site) and
normalize it to a fixed frame rate so audio and video can be compared frame by frame."""

import os
import re
import shutil
import subprocess

FPS = 25
AUDIO_SR = 16000
MAX_HEIGHT = int(os.environ.get("MAX_HEIGHT", "720"))  # lower on small cloud servers (e.g. 480)

SUPPORTED_HOSTS = re.compile(
    r"^https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be|facebook\.com|fb\.watch|fb\.com|instagram\.com)/",
    re.I,
)


class DownloadError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    """System ffmpeg if installed, otherwise the binary bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise DownloadError(
            "ffmpeg not found. Install it (e.g. 'winget install ffmpeg') or 'pip install imageio-ffmpeg'."
        ) from exc


def is_supported_url(url: str) -> bool:
    return bool(SUPPORTED_HOSTS.match(url.strip()))


def download(url: str, out_dir: str, max_seconds: int = 60, progress=None) -> dict:
    """Download the first `max_seconds` of the video. Returns metadata + file path."""
    import yt_dlp

    def hook(d):
        if progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(min(d.get("downloaded_bytes", 0) / total, 1.0))

    opts = {
        "format": f"bv*[height<={MAX_HEIGHT}]+ba/b[height<={MAX_HEIGHT}]/bv*+ba/b",
        "outtmpl": os.path.join(out_dir, "source.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "ffmpeg_location": ffmpeg_exe(),
        "download_ranges": yt_dlp.utils.download_range_func(None, [(0, max_seconds + 2)]),
    }
    # Optional sign-in for private / age-gated / login-walled Facebook videos.
    if os.environ.get("COOKIES_FILE") and os.path.exists(os.environ["COOKIES_FILE"]):
        # yt-dlp writes back to the cookie file, so use a copy (secret files are often read-only)
        tmp_cookies = os.path.join(out_dir, "cookies.txt")
        shutil.copyfile(os.environ["COOKIES_FILE"], tmp_cookies)
        opts["cookiefile"] = tmp_cookies
    if os.environ.get("PROXY_URL"):
        opts["proxy"] = os.environ["PROXY_URL"]
    if os.environ.get("COOKIES_FROM_BROWSER"):
        opts["cookiesfrombrowser"] = (os.environ["COOKIES_FROM_BROWSER"],)

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:
        _remove_cookies(opts)
        msg = str(exc)
        if "login" in msg.lower() or "cookies" in msg.lower():
            msg += (" — this video needs a signed-in account. Set COOKIES_FROM_BROWSER=chrome "
                    "(or COOKIES_FILE=cookies.txt) before starting the server.")
        raise DownloadError(msg) from exc

    _remove_cookies(opts)
    if info and info.get("_type") == "playlist" and info.get("entries"):
        info = info["entries"][0]

    files = [f for f in os.listdir(out_dir) if f.startswith("source.")]
    if not files:
        raise DownloadError("The download finished but no video file was produced.")
    return {
        "path": os.path.join(out_dir, files[0]),
        "title": (info or {}).get("title"),
        "uploader": (info or {}).get("uploader"),
        "duration": (info or {}).get("duration"),
        "webpage_url": (info or {}).get("webpage_url", url),
        "thumbnail": (info or {}).get("thumbnail"),
    }


def _remove_cookies(opts):
    path = opts.get("cookiefile")
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def normalize(src: str, out_dir: str, max_seconds: int = 60) -> dict:
    """Re-encode to constant 25 fps (<=720p) with audio, and extract 16 kHz mono wav."""
    ff = ffmpeg_exe()
    video = os.path.join(out_dir, "video.mp4")
    audio = os.path.join(out_dir, "audio.wav")
    cmd = [
        ff, "-y", "-loglevel", "error", "-i", src, "-t", str(max_seconds),
        "-vf", f"fps={FPS},scale=-2:'min({MAX_HEIGHT},ih)'",
        "-threads", os.environ.get("FFMPEG_THREADS", "0"),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", video,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(video):
        raise DownloadError("Could not decode the video: " + r.stderr.strip()[-400:])

    r = subprocess.run(
        [ff, "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(AUDIO_SR), "-f", "wav", audio],
        capture_output=True, text=True,
    )
    has_audio = r.returncode == 0 and os.path.exists(audio) and os.path.getsize(audio) > 1000
    return {"video": video, "audio": audio if has_audio else None, "fps": FPS}
