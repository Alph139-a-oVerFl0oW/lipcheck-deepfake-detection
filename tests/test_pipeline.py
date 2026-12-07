"""Full pipeline on a generated clip (no face): the uploaded original must not be kept."""

import os
import subprocess

from app import downloader, face, pipeline


class NoFace:
    mode = "stub"

    def __init__(self, models_dir):
        pass

    def detect(self, rgb, ts_ms):
        return None

    def close(self):
        pass


def test_upload_is_deleted_after_conversion(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "Landmarker", NoFace)
    upload = tmp_path / "upload.mp4"
    subprocess.run([downloader.ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25",
                    "-f", "lavfi", "-i", "sine=f=300:sample_rate=16000",
                    "-t", "3", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(upload)], check=True)

    result = pipeline.run_job(str(tmp_path), str(upload), 3, lambda *a, **k: None, is_file=True)

    assert result["verdict"] == "Cannot analyze"
    files = set(os.listdir(tmp_path))
    assert "upload.mp4" not in files          # original removed
    assert "audio.wav" not in files           # temporary audio removed
    assert {"video.mp4", "result.json"} <= files
