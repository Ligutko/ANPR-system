"""Exploratory ML numbers: model pairs under degradations, and per-character OCR confidence.

Usage (from the project root): .venv/Scripts/python.exe -X utf8 thesis/explore_ml.py
Writes thesis/explore_ml_results.json. 25 photos, synthetic degradations: a pilot, not a benchmark.
"""
import json
import logging
import sys

import cv2
import numpy as np
from fast_alpr import ALPR

from explore_ideas import ROOT, farther, motion, rotate  # also loads the default model pair
from anpr.plates import distance, normalize

logging.disable(logging.INFO)

DETECTORS = ["yolo-v9-t-384-license-plate-end2end", "yolo-v9-t-640-license-plate-end2end"]
OCRS = ["cct-xs-v2-global-model", "cct-s-v2-global-model",
        "global-plates-mobile-vit-v2-model", "european-plates-mobile-vit-v2-model"]


def read(alpr, img):
    """Text, per-character confidences and box of the most confident plate."""
    top, top_conf, probs = None, -1.0, []
    for r in alpr.predict(img):
        if r.ocr is None or not r.ocr.text:
            continue
        c = r.ocr.confidence
        p = list(c) if isinstance(c, (list, tuple, np.ndarray)) else [float(c)]
        mean = float(np.mean(p))
        if mean > top_conf:
            top, top_conf, probs = r, mean, p
    if top is None:
        return "", [], None
    return normalize(top.ocr.text), [float(x) for x in probs], top.detection.bounding_box


def conditions(img, plate_px):
    yield "clean", img
    for share in (0.06, 0.05, 0.04):
        target = share * max(img.shape[:2])
        if plate_px >= target:
            yield f"far {share}", farther(img, target / plate_px)
    for share in (0.03, 0.04, 0.05, 0.06):
        yield f"blur {share}", motion(img, share * plate_px)
    for deg in (10, 20, 30):
        yield f"rot {deg}", rotate(img, deg)


def main():
    folder = ROOT / "samples" / "ua_benchmark"
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    items = [(n, cv2.imdecode(np.fromfile(folder / n, np.uint8), cv2.IMREAD_COLOR), normalize(t[0]))
             for n, t in truth.items() if (folder / n).exists()]
    models = {(d, o): ALPR(detector_model=d, ocr_model=o) for d in DETECTORS for o in OCRS}
    base = models[(DETECTORS[0], OCRS[0])]

    scenes = []
    for name, img, t in items:
        box = read(base, img)[2]
        for cond, bad in conditions(img, box.x2 - box.x1):
            scenes.append((name, cond, bad, t))

    out = {"scenes": len(scenes), "images": len(items), "models": {}, "chars": []}
    for (d, o), alpr in models.items():
        stats = {}
        for name, cond, img, t in scenes:
            got, probs, _ = read(alpr, img)
            group = cond.split()[0]
            s = stats.setdefault(group, [0, 0])
            s[0] += got == t
            s[1] += 1
            if (d, o) == (DETECTORS[0], OCRS[0]) and len(got) == len(t) and len(probs) >= len(t):
                out["chars"].append({"img": name, "cond": cond, "got": got, "truth": t,
                                     "conf": probs[:len(t)], "errors": distance(got, t)})
        out["models"][f"{d.split('-license')[0]} + {o}"] = stats

    right, wrong = [], []
    for r in out["chars"]:
        for g, t, c in zip(r["got"], r["truth"], r["conf"]):
            (right if g == t else wrong).append(c)
    out["conf_summary"] = {"right_n": len(right), "wrong_n": len(wrong),
                           "right_median": float(np.median(right)), "wrong_median": float(np.median(wrong))}

    own_one_off = [r for r in out["chars"]
                   if sum(g != t for g, t in zip(r["got"], r["truth"])) == 1]
    exact = [r for r in out["chars"] if r["got"] == r["truth"]]
    rule = []
    for tau in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01):
        kept = sum(next(c for g, t, c in zip(r["got"], r["truth"], r["conf"]) if g != t) < tau
                   for r in own_one_off)
        # a foreign car one digit away, read correctly: forgiven only if that digit looks unsure
        leak = float(np.mean([c < tau for r in exact for c in r["conf"][2:6]]))
        rule.append({"tau": tau, "own_recovered": kept, "own_one_off": len(own_one_off), "foreign_leak": leak})
    out["rule"] = rule

    (ROOT / "thesis" / "explore_ml_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("scenes", out["scenes"], "images", out["images"])
    for name, s in out["models"].items():
        total = sum(v[0] for v in s.values())
        print(f"{name:55} total {total}/{out['scenes']}", {k: f"{v[0]}/{v[1]}" for k, v in s.items()})
    print(out["conf_summary"])
    print("exact readings", len(exact))
    for row in rule:
        print(row)


if __name__ == "__main__":
    main()
