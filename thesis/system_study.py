"""Whole-system study on full car photos (AUTO.RIA Numberplate Dataset, val, CC BY 4.0).

Usage (from the project root): .venv/Scripts/python.exe -X utf8 thesis/system_study.py
Needs thesis/thesis_numbers.json (tau_5: the confidence threshold chosen on the OCR `val` part).
Question: at which stage does the system lose a plate, and what does each rule layer add?
Writes thesis/system_study_results.json.
"""
import json
import logging
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fast_alpr import ALPR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anpr.plates import CYR_TO_LAT, is_standard, normalize  # noqa: E402

logging.disable(logging.INFO)
DATA = ROOT / "data_public" / "ua_full_2024" / "val"
DETECTORS = ["yolo-v9-t-384-license-plate-end2end", "yolo-v9-t-640-license-plate-end2end"]
OCR = "cct-xs-v2-global-model"
SCALES = (1.0, 0.5, 0.33)


def raw_text(text):
    return re.sub(r"[^A-Z0-9]", "", text.translate(CYR_TO_LAT).upper())


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def shrink(img, s):
    """Same frame size, the scene s times smaller (a car 1/s times farther). Returns image and offset."""
    if s == 1.0:
        return img, (0, 0)
    h, w = img.shape[:2]
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full_like(img, 114)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out, (x, y)


def ground_truth():
    meta = json.loads((DATA / "via_region_data.json").read_text(encoding="utf-8"))
    for v in meta.get("_via_img_metadata", meta).values():
        regions = v.get("regions", [])
        regions = list(regions.values()) if isinstance(regions, dict) else regions
        plates = []
        for g in regions:
            sh = g.get("shape_attributes", {})
            xs, ys = sh.get("all_points_x"), sh.get("all_points_y")
            if not xs or not ys:
                continue
            text = normalize(g.get("region_attributes", {}).get("np", "") or "")
            plates.append(((min(xs), min(ys), max(xs), max(ys)), text if is_standard(text) else ""))
        path = DATA / Path(v["filename"]).name
        if plates and path.exists():
            yield path, plates


def main():
    # threshold chosen on the OCR val part for a 5 % false-accept limit (symmetric foreign cases), thesis_numbers.py
    tau = json.loads((ROOT / "thesis" / "thesis_numbers.json").read_text(encoding="utf-8"))["tau_5"]
    # optional: <ocr.onnx> <plate_config.yaml> <tau> = the fine-tuned OCR with its own tau chosen on val
    # (thesis/finetune/finetune_results.json), written to a separate file
    if len(sys.argv) >= 4:
        tau = float(sys.argv[3])
        models = {d: ALPR(detector_model=d, ocr_model=None, ocr_model_path=sys.argv[1], ocr_config_path=sys.argv[2])
                  for d in DETECTORS}
        result_name = "system_study_results_finetuned.json"
    else:
        models = {d: ALPR(detector_model=d, ocr_model=OCR) for d in DETECTORS}
        result_name = "system_study_results.json"
    out = {"tau": tau, "results": {}}
    items = list(ground_truth())
    for det, alpr in models.items():
        stats = {s: {"boxes": 0, "found": 0, "with_text": 0, "text_found": 0, "raw_exact": 0,
                     "norm_exact": 0, "tolerance": 0, "gated": 0, "found_05x": 0} for s in SCALES}
        spent, frames = 0.0, 0
        for path, plates in items:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            for s in SCALES:
                frame, (dx, dy) = shrink(img, s)
                t0 = time.perf_counter()
                found = alpr.predict(frame)
                spent += time.perf_counter() - t0
                frames += 1
                st = stats[s]
                for (x1, y1, x2, y2), truth in plates:
                    box = (x1 * s + dx, y1 * s + dy, x2 * s + dx, y2 * s + dy)
                    best, score = None, 0.0
                    for r in found:
                        b = r.detection.bounding_box
                        v = iou(box, (b.x1, b.y1, b.x2, b.y2))
                        if v > score:
                            best, score = r, v
                    hit = score >= 0.5
                    st["boxes"] += 1
                    st["found"] += hit
                    if not truth:
                        continue
                    st["with_text"] += 1
                    if not hit or best.ocr is None or not best.ocr.text:
                        continue
                    st["text_found"] += 1
                    got = normalize(best.ocr.text)
                    st["raw_exact"] += raw_text(best.ocr.text) == truth
                    st["norm_exact"] += got == truth
                    wrong = [i for i, (a, b) in enumerate(zip(got, truth)) if a != b]
                    one = len(got) == len(truth) and len(wrong) == 1
                    st["tolerance"] += got == truth or one
                    conf = best.ocr.confidence
                    sure = not isinstance(conf, (list, tuple, np.ndarray)) or len(conf) < len(truth)
                    st["gated"] += got == truth or (one and not sure and float(conf[wrong[0]]) < tau)
        out["results"][det.split("-license")[0]] = {"by_scale": stats, "ms_per_frame": 1000 * spent / frames}
        print(det, stats, round(1000 * spent / frames, 1), "ms", flush=True)
    out["images"] = len(items)
    (ROOT / "thesis" / result_name).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
