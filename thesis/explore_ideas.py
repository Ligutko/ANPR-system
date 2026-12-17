"""Exploratory numbers for the thesis: what can be measured on the 25 labelled UA plate photos.

Usage (from the project root): .venv/Scripts/python.exe -X utf8 thesis/explore_ideas.py
Writes thesis/explore_results.json. Degradations are synthetic; they are not a field test.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from fast_alpr import ALPR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anpr.plates import distance, match, normalize  # noqa: E402

LETTERS = "ABCEHIKMOPTX"
alpr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr_model="cct-xs-v2-global-model")


def best(img):
    top, top_conf = None, -1.0
    for r in alpr.predict(img):
        if r.ocr is None or not r.ocr.text:
            continue
        c = r.ocr.confidence
        c = sum(c) / len(c) if isinstance(c, (list, tuple)) else float(c)
        if c > top_conf:
            top, top_conf = r, c
    if top is None:
        return "", None
    return normalize(top.ocr.text), top.detection.bounding_box


def farther(img, s):
    """Same frame size, the scene shrunk s times: a car that is 1/s times farther away."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full_like(img, 114)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def rotate(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), borderValue=(114, 114, 114))


def motion(img, length):
    k = max(1, round(length))
    if k < 2:
        return img
    return cv2.filter2D(img, -1, np.full((1, k), 1.0 / k))


def tally(readings):
    n = len(readings)
    d = [distance(got, truth) for got, truth in readings]
    return {"n": n, "exact": sum(x == 0 for x in d), "one_off": sum(x == 1 for x in d),
            "worse": sum(x > 1 for x in d), "nothing": sum(not got for got, _ in readings),
            "accepted_tol1": sum(match(got, {truth}, 1)[0] == "allowed" for got, truth in readings),
            "accepted_tol0": sum(got == truth for got, truth in readings)}


def neighbours(p):
    for i, ch in enumerate(p):
        alphabet = "0123456789" if 2 <= i <= 5 else LETTERS
        for c in alphabet:
            if c != ch:
                yield p[:i] + c + p[i + 1:]


def random_plate(rng, series=None):
    a, b = series or ("".join(rng.choices(LETTERS, k=2)), "".join(rng.choices(LETTERS, k=2)))
    return a + f"{rng.randrange(10000):04d}" + b


def false_accept(n_listed, series=None, seed=1):
    """Exact share of foreign plates that fall within one substitution of exactly one listed plate."""
    rng = random.Random(seed)
    listed = set()
    while len(listed) < n_listed:
        listed.add(random_plate(rng, series))
    hits = {}
    for a in listed:
        for q in neighbours(a):
            if q in listed or (series and (q[:2], q[6:]) != series):
                continue
            hits[q] = hits.get(q, 0) + 1
    accepted = sum(v == 1 for v in hits.values())
    space = (10 ** 4 if series else len(LETTERS) ** 4 * 10 ** 4) - n_listed
    bound = (36 if series else 80) * n_listed / space
    return {"listed": n_listed, "exact_share": accepted / space, "upper_bound_formula": bound}


def main():
    folder = ROOT / "samples" / "ua_benchmark"
    truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
    items = [(cv2.imdecode(np.fromfile(folder / n, np.uint8), cv2.IMREAD_COLOR), normalize(t[0]), n)
             for n, t in truth.items() if (folder / n).exists()]
    base = []
    for img, t, name in items:
        got, box = best(img)
        pw = (box.x2 - box.x1) if box else None
        base.append({"name": name, "truth": t, "got": got, "plate_px": pw, "frame_w": img.shape[1],
                     "frame_h": img.shape[0]})
    res = {"images": len(items), "base": base, "base_tally": tally([(b["got"], b["truth"]) for b in base])}

    res["distance"] = {}
    for share in (0.30, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04):
        readings, widths = [], []
        for (img, t, _), b in zip(items, base):
            if not b["plate_px"]:
                continue
            target = share * max(img.shape[:2])
            if b["plate_px"] < target:
                continue
            readings.append((best(farther(img, target / b["plate_px"]))[0], t))
            widths.append(target)
        if readings:
            res["distance"][share] = tally(readings) | {"median_plate_px": float(np.median(widths))}

    res["rotation"] = {a: tally([(best(rotate(img, a))[0], t) for img, t, _ in items])
                       for a in (0, 5, 10, 15, 20, 25, 30, 40, 90)}

    res["motion_blur"] = {}
    for share in (0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20):
        res["motion_blur"][share] = tally(
            [(best(motion(img, share * b["plate_px"]))[0], t)
             for (img, t, _), b in zip(items, base) if b["plate_px"]])

    res["false_accept_random"] = [false_accept(n) for n in (10, 100, 500)]
    res["false_accept_same_series"] = [false_accept(n, series=("AA", "BC")) for n in (5, 10, 50)]

    (ROOT / "thesis" / "explore_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("images", res["images"], "base", res["base_tally"])
    print("frames", sorted({(b["frame_w"], b["frame_h"]) for b in base})[:8])
    for key in ("distance", "rotation", "motion_blur"):
        print(f"--- {key}")
        for level, t in res[key].items():
            print(level, t)
    for key in ("false_accept_random", "false_accept_same_series"):
        print(f"--- {key}")
        for row in res[key]:
            print(row)


if __name__ == "__main__":
    main()
