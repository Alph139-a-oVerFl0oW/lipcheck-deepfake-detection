"""HTTP API behaviour (the heavy video pipeline is replaced by a stub)."""

import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_DIR", str(tmp_path / "jobs"))
    import importlib

    import app.main as main
    importlib.reload(main)

    def fake_run_job(job_dir, source, max_seconds, update, is_file=False):
        update("Tracking the mouth", 0.5)
        (tmp_path / "jobs").mkdir(exist_ok=True)
        with open(f"{job_dir}/frame_0.jpg", "wb") as f:
            f.write(b"\xff\xd8\xff\xd9")
        with open(f"{job_dir}/secret.txt", "w") as f:
            f.write("nope")
        return {"verdict": "Likely authentic", "score": 10, "source": source, "max_seconds": max_seconds}

    monkeypatch.setattr(main.pipeline, "run_job", fake_run_job)
    return TestClient(main.app), main


def _wait(c, job_id):
    for _ in range(100):
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_health_and_pages(client):
    c, _ = client
    h = c.get("/healthz").json()
    assert h["ok"] is True and "free_disk_mb" in h and "active_jobs" in h
    r = c.get("/")
    assert r.status_code == 200 and "LipCheck" in r.text
    assert "LIPCHECK_API" in c.get("/config.js").text
    assert "max_seconds" in c.get("/api/config").json()


def test_rejects_bad_links(client):
    c, _ = client
    assert c.post("/api/analyze", json={"url": "not a link"}).status_code == 400
    assert c.post("/api/analyze", json={"url": "https://example.com/v.mp4"}).status_code == 400


def test_link_job_runs_and_clamps_length(client):
    c, main = client
    r = c.post("/api/analyze", json={"url": "https://youtu.be/abc", "max_seconds": 99999})
    assert r.status_code == 200
    j = _wait(c, r.json()["job_id"])
    assert j["status"] == "done"
    assert j["result"]["max_seconds"] == main.MAX_SECONDS


def test_upload_job(client):
    c, _ = client
    r = c.post("/api/analyze-file", files={"file": ("clip.mp4", b"0" * 1000, "video/mp4")},
               data={"max_seconds": "30"})
    assert r.status_code == 200
    assert _wait(c, r.json()["job_id"])["status"] == "done"


def test_only_frame_images_are_served(client):
    c, _ = client
    job = c.post("/api/analyze", json={"url": "https://youtu.be/abc"}).json()["job_id"]
    _wait(c, job)
    assert c.get(f"/api/jobs/{job}/frames/frame_0.jpg").status_code == 200
    assert c.get(f"/api/jobs/{job}/frames/secret.txt").status_code == 404
    assert c.get(f"/api/jobs/{job}/frames/..%2Fsecret.txt").status_code == 404


def test_unknown_job(client):
    c, _ = client
    assert c.get("/api/jobs/doesnotexist").status_code == 404


def test_cors_header(client):
    c, _ = client
    r = c.get("/healthz", headers={"Origin": "https://someone.github.io"})
    assert r.headers.get("access-control-allow-origin") in ("*", "https://someone.github.io")


def _old_dir(root, name, age_s):
    import os
    d = root / name
    d.mkdir(parents=True)
    (d / "video.mp4").write_bytes(b"x" * 10)
    t = time.time() - age_s
    os.utime(d, (t, t))
    return d


def test_cleanup_removes_only_expired_finished_jobs(client, tmp_path):
    c, main = client
    jobs_root = tmp_path / "jobs"
    old = _old_dir(jobs_root, "oldjob", main.JOB_TTL + 60)
    recent = _old_dir(jobs_root, "newjob", 10)
    busy = _old_dir(jobs_root, "busyjob", main.JOB_TTL + 60)
    main.jobs["busyjob"] = {"status": "running", "created": time.time() - main.JOB_TTL - 60}
    main.jobs["oldjob"] = {"status": "done", "created": time.time() - main.JOB_TTL - 60}

    assert main.cleanup_once() == 1
    assert not old.exists() and recent.exists() and busy.exists()
    assert "oldjob" not in main.jobs and "busyjob" in main.jobs


def test_background_cleanup_runs_on_its_own(client, tmp_path, monkeypatch):
    _, main = client
    monkeypatch.setattr(main, "CLEANUP_INTERVAL", 0.05)
    old = _old_dir(tmp_path / "jobs", "stale", main.JOB_TTL + 60)
    with TestClient(main.app):          # starts the app's lifespan (and the cleaner thread)
        assert not old.exists()         # removed by the startup cleanup
        stale2 = _old_dir(tmp_path / "jobs", "stale2", main.JOB_TTL + 60)
        for _ in range(40):
            if not stale2.exists():
                break
            time.sleep(0.05)
        assert not stale2.exists()


def test_busy_message_when_disk_is_low(client, monkeypatch):
    c, main = client
    monkeypatch.setattr(main, "free_disk_mb", lambda: 10.0)
    r = c.post("/api/analyze", json={"url": "https://youtu.be/abc"})
    assert r.status_code == 503 and "busy" in r.json()["detail"]
    r = c.post("/api/analyze-file", files={"file": ("a.mp4", b"0" * 10, "video/mp4")})
    assert r.status_code == 503


def test_oversized_upload_leaves_nothing_behind(client, monkeypatch, tmp_path):
    c, main = client
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
    before = set((tmp_path / "jobs").iterdir())
    r = c.post("/api/analyze-file", files={"file": ("big.mp4", b"0" * 5000, "video/mp4")})
    assert r.status_code == 413
    assert set((tmp_path / "jobs").iterdir()) == before


def test_fb_watch_short_links_get_clear_advice(client):
    c, _ = client
    r = c.post("/api/analyze", json={"url": "https://fb.watch/LmspQbXxBC/"})
    assert r.status_code == 400
    assert "share" in r.json()["detail"].lower() and "fb.watch" in r.json()["detail"]
    # full links and share links are accepted
    for ok in ("https://www.facebook.com/share/v/191ubuJuFQ/",
               "https://www.facebook.com/mjfmunshiganj/videos/1037603269280743/"):
        assert c.post("/api/analyze", json={"url": ok}).status_code == 200
