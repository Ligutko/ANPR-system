"""The stand loop: trigger -> frames -> recognise -> match the list -> signal -> log."""
import signal as sigmod
import time
from pathlib import Path

import cv2

from .camera import CameraError, open_camera
from .io import make_signal, make_trigger
from .plates import match
from .recognizer import Recognizer
from .store import Store


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.store = Store(cfg["data"]["db"])
        if Path(cfg["data"]["allowed_csv"]).exists():
            self.store.import_csv(cfg["data"]["allowed_csv"])
        self.allowed = self.store.allowed()
        m = cfg["models"]
        self.recognizer = Recognizer(m["detector"], m["ocr"], m["threads"])

    def check_frames(self, frames: list) -> dict:
        t0 = time.perf_counter()
        reading = self.recognizer.read(frames)
        if reading.text:
            status, matched = match(reading.text, set(self.allowed), self.cfg["match"]["max_distance"])
        else:
            status, matched = "unreadable", None
        ms = int((time.perf_counter() - t0) * 1000)
        photo = self._save_photo(frames[0], status)
        self.store.log(reading.text, status, matched, round(reading.confidence, 3), reading.votes, ms, photo)
        return {
            "status": status, "plate": reading.text, "matched": matched,
            "note": self.allowed.get(matched, "") if matched else "",
            "confidence": reading.confidence, "votes": reading.votes, "frames": reading.frames, "ms": ms,
        }

    def _save_photo(self, frame, status: str) -> str | None:
        mode = self.cfg["data"]["save_photos"]
        if mode == "none" or (mode == "red_yellow" and status == "allowed") or (mode == "denied" and status != "denied"):
            return None
        d = Path(self.cfg["data"]["photos_dir"])
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{time.strftime('%Y%m%d_%H%M%S')}_{status}.jpg"
        cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return str(p)


def _jpeg(frame) -> bytes:
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def _raise_interrupt(*_) -> None:
    raise KeyboardInterrupt


def run(cfg: dict) -> None:
    pipe = Pipeline(cfg)
    web = None
    wcfg = cfg.get("web", {})
    if wcfg.get("enabled"):
        from .web import WebState, start_server
        web = WebState()
        start_server(web, wcfg["host"], wcfg["port"])
        print(f"Сторінка: http://{wcfg['host']}:{wcfg['port']}/", flush=True)
    trigger = make_trigger(cfg["trigger"], web)
    signal = make_signal(cfg["signal"])
    # SIGTERM (systemctl stop) must run the cleanup below, e.g. give the board LED back to its stock trigger
    sigmod.signal(sigmod.SIGTERM, _raise_interrupt)
    camera = None
    print(f"Готово. У списку {len(pipe.allowed)} номерів. Режим кнопки: {cfg['trigger']['mode']}.", flush=True)
    try:
        while trigger.wait():
            if web:
                web.set_busy(True)
            try:
                # opened per use and retried: a phone camera may start after the service
                if camera is None:
                    camera = open_camera(cfg["camera"])
                frames = camera.grab(cfg["camera"]["frames"])
            except CameraError as e:
                print(f"  ПОМИЛКА КАМЕРИ: {e}", flush=True)
                if camera is not None:
                    camera.release()
                    camera = None
                if web:
                    web.publish({"status": "error", "plate": "", "matched": None, "note": str(e)})
                    web.set_busy(False)
                continue
            try:
                r = pipe.check_frames(frames)
                if web:
                    web.publish(r, _jpeg(frames[0]))
                signal.show(r["status"], r["matched"] or r["plate"], r["note"])
                print(f"  прочитано: {r['plate'] or '—'}  збіг кадрів: {r['votes']}/{r['frames']}  "
                      f"впевненість: {r['confidence']:.2f}  час: {r['ms']} мс", flush=True)
            finally:
                if web:
                    web.set_busy(False)
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.release()
        signal.close()
