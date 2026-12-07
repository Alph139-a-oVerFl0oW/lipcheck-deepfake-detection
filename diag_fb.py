import http.cookiejar, urllib.request, urllib.error, urllib.parse
UAS = {
  "browser": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
  "fbcrawler": "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)",
  "mobile": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
}
class NoR(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
for link in ["https://fb.watch/LmspQbXxBC/", "https://fb.watch/LlEyjf4xe_/"]:
    for name, ua in UAS.items():
        print(f"\n##### {link}  UA={name}")
        jar = http.cookiejar.CookieJar()
        op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar), NoR())
        cur = link
        for hop in range(8):
            try:
                with op.open(urllib.request.Request(cur, headers={"User-Agent": ua, "Accept-Language": "en-US,en;q=0.9"}), timeout=15) as r:
                    body = r.read(400000).decode("utf-8", "ignore")
                    import re
                    ids = sorted(set(re.findall(r'(?:videos/|v=|reel/|video_id["\\]*:["\\]*)(\d{10,20})', body)))[:5]
                    canon = re.findall(r'<link rel="canonical" href="([^"]+)"', body)[:1]
                    og = re.findall(r'<meta property="og:url" content="([^"]+)"', body)[:1]
                    print(f"  {hop}: 200 {cur[:150]}  ids={ids} canonical={canon} og={og}")
                    break
            except urllib.error.HTTPError as e:
                loc = e.headers.get("Location")
                print(f"  {hop}: {e.code} {cur[:150]}\n      -> {loc[:220] if loc else None}")
                if not loc: break
                cur = urllib.parse.urljoin(cur, loc)
            except Exception as e:
                print("  error", e); break
