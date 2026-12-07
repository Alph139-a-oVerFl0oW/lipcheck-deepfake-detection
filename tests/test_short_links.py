"""Facebook short links: redirects that loop unless cookies are kept, and login walls."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import downloader


class FakeFacebook(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _redirect(self, location, cookie=None):
        self.send_response(302)
        self.send_header("Location", location)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()

    def do_GET(self):
        has_cookie = "datr=1" in (self.headers.get("Cookie") or "")
        if self.path == "/abc/":                       # like fb.watch/abc/
            self._redirect("/hop", cookie="datr=1; Path=/")
        elif self.path == "/hop":                      # loops back without the cookie
            self._redirect("/facebook.com/watch/?v=123" if has_cookie else "/abc/")
        elif self.path == "/walled/":
            self._redirect("/login/?next=https%3A%2F%2Fwww.facebook.com%2Freel%2F999")
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), FakeFacebook)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_follows_cookie_gated_redirects(server):
    out = downloader._follow_redirects(server + "/abc/")
    assert out.endswith("/facebook.com/watch/?v=123")


def test_login_wall_uses_next_target(server):
    assert downloader._follow_redirects(server + "/walled/") == "https://www.facebook.com/reel/999"


def test_non_short_links_are_untouched():
    url = "https://www.youtube.com/watch?v=abc"
    assert downloader.expand_short_url(url) == url


@pytest.mark.parametrize("raw,expected", [
    ("ERROR: [generic] x: Unable to download webpage: HTTP Error 302: Found (redirect loop detected)", "Facebook"),
    ("ERROR: [youtube] x: Sign in to confirm you're not a bot", "YouTube blocked"),
    ("ERROR: Unsupported URL: https://example.com", "No video was found"),
    ("ERROR: [youtube] x: Video unavailable", "unavailable"),
])
def test_friendly_errors(raw, expected):
    msg = downloader.friendly_error(raw)
    assert expected in msg
    assert "ERROR:" not in msg


def test_blocked_fb_watch_link_explains_what_to_do(monkeypatch):
    # Facebook loops to its login page and never reveals the video
    monkeypatch.setattr(downloader, "expand_short_url", lambda u: u)
    with pytest.raises(downloader.DownloadError) as e:
        downloader.resolve_link("https://fb.watch/LmspQbXxBC/")
    assert "Copy link" in str(e.value) and "fb.watch" in str(e.value)


def test_fb_watch_link_is_used_when_it_can_be_expanded(monkeypatch):
    full = "https://www.facebook.com/mjfmunshiganj/videos/1037603269280743/"
    monkeypatch.setattr(downloader, "expand_short_url", lambda u: full)
    assert downloader.resolve_link("https://fb.watch/LmspQbXxBC/") == full


def test_full_and_share_links_pass_through():
    for u in ("https://www.facebook.com/share/v/191ubuJuFQ/",
              "https://www.facebook.com/mjfmunshiganj/videos/1037603269280743/"):
        assert downloader.resolve_link(u) == u
