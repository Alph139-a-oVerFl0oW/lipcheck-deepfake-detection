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
    assert c.get("/healthz").json() == {"ok": True}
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
