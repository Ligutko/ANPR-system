"""Benchmark plate detector + OCR models on labelled Ukrainian plate photos.

Usage: python tools/benchmark.py samples/ua_benchmark
Reads truth.json ({"1.jpeg": ["AT6883CM"], ...}), runs each model pair, prints accuracy and time per image.
"""
import json
import sys
import time
from pathlib import Path

import cv2
from fast_alpr import ALPR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anpr.plates import normalize, distance  # noqa: E402

DETECTORS = ["yolo-v9-t-384-license-plate-end2end", "yolo-v9-t-640-license-plate-end2end"]
OCRS = [
    "cct-xs-v2-global-model",
    "cct-s-v2-global-model",
    "global-plates-mobile-vit-v2-model",
    "european-plates-mobile-vit-v2-model",
]


def best_text(results):
    """Pick the OCR text of the most confident detection."""
    best, best_conf = "", -1.0
    for r in results:
        if r.ocr is None or not r.ocr.text:
            continue
        conf = r.ocr.confidence
        conf = sum(conf) / len(conf) if isinstance(conf, (list, tuple)) else float(conf)
        if conf > best_conf:
            best, best_conf = r.ocr.text, conf
    return best


def main(folder: str) -> None:
    root = Path(folder)
    truth = json.loads((root / "truth.json").read_text(encoding="utf-8"))
    items = [(root / name, plates[0]) for name, plates in truth.items() if (root / name).exists()]
    frames = [(p.name, cv2.imread(str(p)), t) for p, t in items]
    print(f"images: {len(frames)}")
    for det in DETECTORS:
        for ocr in OCRS:
            alpr = ALPR(detector_model=det, ocr_model=ocr)
            alpr.predict(frames[0][1])  # warm-up
            exact = near = 0
            misses = []
            t0 = time.perf_counter()
            for name, img, t in frames:
                got = normalize(best_text(alpr.predict(img)))
                d = distance(got, normalize(t))
                exact += d == 0
                near += d <= 1
                if d:
                    misses.append(f"{name}:{t}->{got or '-'}")
            ms = (time.perf_counter() - t0) / len(frames) * 1000
            n = len(frames)
            print(f"{det.split('-license')[0]:16} {ocr:38} exact {exact}/{n}  within1 {near}/{n}  {ms:6.0f} ms/img")
            print("    misses:", ", ".join(misses) or "none")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/ua_benchmark")
