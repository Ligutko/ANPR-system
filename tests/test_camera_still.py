"""Phone camera over HTTP (one picture per request) and frame rotation. No models needed."""
import http.server
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr.camera import CameraError, FolderCamera, Rotated, StillUrlCamera, open_camera

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "selfcheck" / "14.jpg"


@pytest.fixture()
def phone():
    """A fake IP Webcam: /shot.jpg returns a different picture each time (brightness counts requests)."""
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/shot.jpg":
                self.send_response(404)
                self.end_headers()
                return
            hits.append(1)
            img = np.full((60, 120, 3), min(len(hits), 255), dtype="uint8")
            body = cv2.imencode(".jpg", img)[1].tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", hits
    srv.shutdown()


def test_each_grab_is_a_new_request(phone):
    base, hits = phone
    cam = StillUrlCamera(base + "/shot.jpg", gap_s=0)
    n0 = len(hits)
    frames = cam.grab(3)
    assert len(frames) == 3 and len(hits) == n0 + 3
    means = [int(f.mean()) for f in frames]
    assert means == sorted(means) and len(set(means)) == 3  # three different, increasing pictures: nothing cached


def test_open_camera_picks_still_for_jpg_urls(phone):
    base, _ = phone
    cam = open_camera({"source": base + "/shot.jpg", "width": 1, "height": 1})
    assert isinstance(cam, StillUrlCamera)


def test_unreachable_phone_is_a_clear_camera_error():
    with pytest.raises(CameraError, match="not reachable"):
        StillUrlCamera("http://127.0.0.1:9/shot.jpg", timeout=1)


def test_wrong_path_is_a_camera_error(phone):
    base, _ = phone
    with pytest.raises(CameraError):
        StillUrlCamera(base + "/nope.jpg")


def test_rotation_turns_clockwise_and_rejects_odd_angles(tmp_path):
    img = np.zeros((40, 100, 3), dtype="uint8")
    img[:, :10] = 255  # white strip on the left edge
    (tmp_path / "a.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())  # imwrite fails on Cyrillic paths
    cam = open_camera({"source": str(tmp_path), "width": 1, "height": 1, "rotate": 90})
    assert isinstance(cam, Rotated)
    out = cam.grab(1)[0]
    assert out.shape[:2] == (100, 40)          # width and height swapped
    assert out[:10, :].min() == 255 and out[10:, :].max() == 0   # left edge became the top edge (clockwise)
    with pytest.raises(ValueError):
        Rotated(FolderCamera(str(tmp_path)), 45)


def _patch_urlopen(monkeypatch, fail_first: int):
    """Make the first `fail_first` requests fail like a dropped Wi-Fi packet; the rest go through."""
    import urllib.request as ur
    real, calls = ur.urlopen, {"n": 0}

    def urlopen(url, timeout=None):
        calls["n"] += 1
        if calls["n"] <= fail_first:
            raise OSError("simulated drop")
        return real(url, timeout=timeout)

    monkeypatch.setattr(ur, "urlopen", urlopen)
    return calls


def test_one_failed_request_is_retried(phone, monkeypatch):
    base, _ = phone
    cam = StillUrlCamera(base + "/shot.jpg", timeout=2, gap_s=0)
    calls = _patch_urlopen(monkeypatch, fail_first=1)
    assert len(cam.grab(1)) == 1 and calls["n"] == 2


def test_three_failures_in_a_row_give_a_camera_error(phone, monkeypatch):
    base, _ = phone
    cam = StillUrlCamera(base + "/shot.jpg", timeout=2, gap_s=0)
    _patch_urlopen(monkeypatch, fail_first=3)
    with pytest.raises(CameraError, match="not reachable"):
        cam.grab(1)
