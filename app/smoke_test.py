"""Container smoke test (used by CI): runs the real pipeline on a generated clip.

Checks that ffmpeg, MediaPipe (with its model) and the scoring all work inside the image.
Run:  python app/smoke_test.py
"""

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import downloader, face, pipeline  # noqa: E402


def main():
    lm = face.Landmarker(pipeline.MODELS_DIR)
    print("MediaPipe landmarker OK, mode:", lm.mode)
    lm.close()

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "clip.mp4")
        subprocess.run([downloader.ffmpeg_exe(), "-y", "-loglevel", "error",
                        "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
                        "-f", "lavfi", "-i", "sine=f=300:sample_rate=44100",
                        "-t", "6", "-c:v", "libx264", "-c:a", "aac", "-shortest", src], check=True)
        stages = []
        result = pipeline.run_job(d, src, 5, lambda s, p, **k: stages.append(s), is_file=True)
        assert stages[-1] == "Done", stages
        assert "verdict" in result and "timeline" in result
        json.dumps(result)
        print("Pipeline OK:", result["verdict"], "| frames:", result["stats"])


if __name__ == "__main__":
    main()
