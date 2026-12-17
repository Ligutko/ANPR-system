"""Frame sources: a real USB camera (OpenCV / V4L2) or a fake camera that cycles images from a folder."""
import itertools
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


class FolderCamera:
    """Fake camera for the PC and for self-checks: each grab returns the next image, repeated n times."""

    def __init__(self, folder: str):
        files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not files:
            raise CameraError(f"no images in {folder}")
        self._cycle = itertools.cycle(files)
        self.current = None

    def grab(self, n: int = 1) -> list:
        self.current = next(self._cycle)
        img = cv2.imdecode(np.fromfile(str(self.current), dtype=np.uint8), cv2.IMREAD_COLOR)  # imread fails on Cyrillic Windows paths
        if img is None:
            raise CameraError(f"cannot read {self.current}")
        return [img] * n

    def release(self) -> None:
        pass


class UsbCamera:
    def __init__(self, source: str, width: int, height: int, flush: int = 5):
        src = int(source) if source.isdigit() else source
        is_stream = source.startswith(("http://", "https://", "rtsp://"))  # phone camera app over the network
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") and not is_stream else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(src, backend)
        if not self.cap.isOpened():
            raise CameraError(f"camera {source} not found (is it plugged into USB? check: v4l2-ctl --list-devices)")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.flush = flush
        self.current = source

    def grab(self, n: int = 1) -> list:
        for _ in range(self.flush):
            self.cap.grab()
        frames = []
        for _ in range(n):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                frames.append(frame)
        if not frames:
            raise CameraError("camera opened but returned no frames")
        return frames

    @property
    def resolution(self) -> tuple[int, int]:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def release(self) -> None:
        self.cap.release()


class StillUrlCamera:
    """Phone camera app (IP Webcam: http://IP:8080/shot.jpg) that serves one fresh JPEG per request.

    Every grab is a new HTTP request, so there is no stream buffer and never an old picture
    (a kept-open MJPEG stream returned frames from minutes ago).
    """

    def __init__(self, url: str, timeout: float = 10.0, gap_s: float = 0.15):
        self.url, self.timeout, self.gap_s = url, timeout, gap_s
        self.current = url
        self._fetch()  # fail now, with a clear message, if the phone is not reachable

    def _fetch(self, attempts: int = 3):
        """One picture. Phone Wi-Fi drops packets, so a failed request is repeated before giving up."""
        data, error = None, None
        for _ in range(attempts):
            try:
                with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
                    data = r.read()
                break
            except (OSError, ValueError) as e:  # URLError, timeouts, connection reset
                error = e
        if data is None:
            raise CameraError(f"phone camera {self.url} is not reachable: {error}") from error
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise CameraError(f"{self.url} did not return a picture")
        return frame

    def grab(self, n: int = 1) -> list:
        frames = []
        for i in range(n):
            if i:
                time.sleep(self.gap_s)
            frames.append(self._fetch())
        return frames

    def release(self) -> None:
        pass


_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Rotated:
    """Turns every frame of the wrapped camera clockwise (a phone held upright gives sideways pictures)."""

    def __init__(self, inner, degrees: int):
        if degrees not in _ROTATE:
            raise ValueError(f"camera rotate must be 0, 90, 180 or 270, not {degrees}")
        self.inner, self.code = inner, _ROTATE[degrees]

    def grab(self, n: int = 1) -> list:
        return [cv2.rotate(f, self.code) for f in self.inner.grab(n)]

    def release(self) -> None:
        self.inner.release()

    def __getattr__(self, name):  # current, resolution, ...
        return getattr(self.inner, name)


def open_camera(cfg: dict):
    src = str(cfg["source"])
    if Path(src).is_dir():
        cam = FolderCamera(src)
    elif src.startswith(("http://", "https://")) and urlparse(src).path.lower().endswith((".jpg", ".jpeg")):
        cam = StillUrlCamera(src)
    else:
        cam = UsbCamera(src, cfg["width"], cfg["height"], cfg.get("flush", 5))
    degrees = int(cfg.get("rotate", 0))
    return Rotated(cam, degrees) if degrees else cam
