"""Download a video from YouTube / Facebook (or any yt-dlp supported site) and
normalize it to a fixed frame rate so audio and video can be compared frame by frame."""

import http.cookiejar
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request

FPS = 25
AUDIO_SR = 16000
MAX_HEIGHT = int(os.environ.get("MAX_HEIGHT", "720"))  # lower on small cloud servers (e.g. 480)

SUPPORTED_HOSTS = re.compile(
    r"^https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be|facebook\.com|fb\.watch|fb\.com|instagram\.com)/",
    re.I,
)


BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

FB_VIDEO = re.compile(r"facebook\.com/(watch|reel|share|[^/?#]+/videos/|video\.php|story\.php)", re.I)


# From cloud servers, Facebook now sends fb.watch short links to a login page that redirects
# forever, so the video can't be found from them (on a home connection they may still work).
# Full links and Share -> Copy link (facebook.com/share/v/...) work everywhere.
FB_SHORT_LINK_MSG = (
    "Facebook did not let our server open this short link (fb.watch/...): it sends it to a "
    "login page. Please use the full link instead: on Facebook press Share → Copy link "
    "(it starts with facebook.com/share/...), or open the video and copy the address from the "
    "browser's address bar (e.g. facebook.com/.../videos/... or facebook.com/reel/...)."
)


def is_fb_short_link(url: str) -> bool:
    return bool(re.match(r"^https?://(www\.|m\.)?fb\.watch/", url.strip(), re.I))


class DownloadError(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def expand_short_url(url: str, max_hops: int = 10, timeout: float = 15.0) -> str:
    """Follow redirects of short links (fb.watch/...) one hop at a time, keeping cookies.

    Facebook's short links bounce through pages that set cookies; without them the
    redirects loop forever. Stops at the first real Facebook video address, or at the
    `next=` target of a login page. Returns the original URL if nothing better is found.
    """
    if not re.match(r"^https?://(www\.)?(fb\.watch|fb\.com)/", url, re.I):
        return url
    return _follow_redirects(url, max_hops, timeout)


def _follow_redirects(url: str, max_hops: int = 10, timeout: float = 15.0) -> str:
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar), _NoRedirect())
    cur, seen = url, set()
    for _ in range(max_hops):
        if cur in seen:
            break
        seen.add(cur)
        req = urllib.request.Request(cur, headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"})
        try:
            with opener.open(req, timeout=timeout):
                return cur  # page loaded without a redirect
        except urllib.error.HTTPError as e:
            loc = e.headers.get("Location") if e.code in (301, 302, 303, 307, 308) else None
            if not loc:
                break
            nxt = urllib.parse.urljoin(cur, loc)
            parsed = urllib.parse.urlparse(nxt)
            if "login" in parsed.path:  # login wall: the real address is in ?next=
                target = urllib.parse.parse_qs(parsed.query).get("next", [None])[0]
                return target or url
            if FB_VIDEO.search(nxt):
                return nxt
            cur = nxt
        except (urllib.error.URLError, OSError):
            break
    return cur if cur != url and FB_VIDEO.search(cur) else url


def friendly_error(msg: str) -> str:
    """Turn yt-dlp's technical errors into something a non-technical user can act on."""
    m = msg.lower()
    tail = " You can also download the video yourself and use 'Upload a video file'."
    if "sign in to confirm" in m or "not a bot" in m:
        return ("YouTube blocked the download from our server (it often does this to cloud servers)." + tail)
    if "fb.watch" in m:
        return FB_SHORT_LINK_MSG
    if "redirect loop" in m or "login" in m or "log in" in m or "cookies" in m:
        return ("Facebook did not let our server open this video. It may be private, only for friends, "
                "or Facebook may require signing in." + tail)
    if "private" in m:
        return "This video is private, so it can't be analyzed." + tail
    if "unsupported url" in m or "no video formats" in m or "unable to extract" in m:
        return ("No video was found at this link. Make sure it points to one video "
                "(not a profile, page or playlist)." + tail)
    if "unavailable" in m or "removed" in m or "404" in m:
        return "This video is unavailable (removed, region-locked or the link is wrong)." + tail
    return "Could not download the video: " + msg.replace("ERROR: ", "", 1)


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


def resolve_link(url: str) -> str:
    """Expand short links. For fb.watch links that Facebook won't reveal, explain what to do."""
    if is_fb_short_link(url):
        full = expand_short_url(url)
        if is_fb_short_link(full) or not FB_VIDEO.search(full):
            raise DownloadError(FB_SHORT_LINK_MSG)
        return full
    return expand_short_url(url)


def download(url: str, out_dir: str, max_seconds: int = 60, progress=None) -> dict:
    """Download the first `max_seconds` of the video. Returns metadata + file path."""
    url = resolve_link(url)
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
        "http_headers": {"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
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
        raise DownloadError(friendly_error(str(exc))) from exc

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
