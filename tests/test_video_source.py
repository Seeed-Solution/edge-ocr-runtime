"""The runtime with an unreachable camera: status is served, credentials are not."""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import core.app as app

ROOT = Path(__file__).resolve().parents[1]
BACKEND = MagicMock()
BACKEND.name = "fake"  # `name` is reserved by the MagicMock constructor


@pytest.mark.parametrize("uri", [
    "rtsp://admin:s3cret@127.0.0.1:9/live",
    "rtsp://admin:x@s3cret%21@127.0.0.1:9/live",
    "rtsp://127.0.0.1:9/user=admin&password=s3cret&channel=1",
])
def test_unreachable_camera_leaks_no_credentials(uri, tmp_path, monkeypatch, capfd, caplog):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "source": {"uri": uri, "fps": 5},
        "model": {"accelerator": "rknn", "det_path": "", "rec_path": "", "dict_path": ""},
        "mqtt": {"host": "127.0.0.1", "port": 9},
        "http": {"port": port},
    }))
    bodies = {}

    def probe():
        try:
            time.sleep(2.5)
            for path in ("/healthz", "/events", "/"):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as reply:
                    bodies[path] = reply.read().decode()
        finally:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(app, "create_backend", lambda *_a, **_k: BACKEND)
    monkeypatch.setattr(app, "EdgeOcrPipeline", MagicMock())
    monkeypatch.setattr(sys, "argv", ["app", "--config", str(config)])
    thread = threading.Thread(target=probe)
    thread.start()
    assert app.main() == 0
    thread.join()

    video = json.loads(bodies["/healthz"])["video"]
    assert video["decoder"] in ("cv2_ffmpeg", "gstreamer_mpp")
    assert video["connected"] is False
    out, err = capfd.readouterr()
    assert "s3cret" not in "".join(bodies.values()) + out + err + caplog.text


def test_images_install_the_declared_base_commit():
    ref = re.search(r"retail-vision\n  ref: ([0-9a-f]{40})", (ROOT / "project.yaml").read_text())[1]
    for dockerfile in (ROOT / "docker").glob("Dockerfile.*"):
        assert f"retail-vision/archive/{ref}.tar.gz" in dockerfile.read_text()
