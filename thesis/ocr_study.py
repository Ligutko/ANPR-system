"""OCR stage on the AUTO.RIA UA crops (CC BY 4.0): models under degradations and the confidence-gated rule.

Usage (from the project root): .venv/Scripts/python.exe -X utf8 thesis/ocr_study.py
Thresholds and the small logistic model are fitted on `val` only and reported on `test`.
Writes thesis/ocr_study_results.json.
"""
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from fast_alpr import ALPR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anpr.plates import is_standard, normalize  # noqa: E402

logging.disable(logging.INFO)
DATA = ROOT / "data_public" / "ua_ocr_2025"
OCRS = ["cct-xs-v2-global-model", "cct-s-v2-global-model",
        "global-plates-mobile-vit-v2-model", "european-plates-mobile-vit-v2-model"]


def motion(img, share):
    k = max(1, round(share * img.shape[1]))
    return img if k < 2 else cv2.filter2D(img, -1, np.full((1, k), 1.0 / k))


def lowres(img, width):
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, max(8, round(h * width / w))), interpolation=cv2.INTER_AREA)


def rotate(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


CONDITIONS = {
    "clean": lambda im: im,
    "blur 3%": lambda im: motion(im, 0.03),
    "blur 5%": lambda im: motion(im, 0.05),
    "width 64px": lambda im: lowres(im, 64),
    "width 48px": lambda im: lowres(im, 48),
    "rotate 5": lambda im: rotate(im, 5),
    "rotate 10": lambda im: rotate(im, 10),
}


def load(split):
    items = []
    for ann in sorted((DATA / split / "ann").glob("*.json")):
        meta = json.loads(ann.read_text(encoding="utf-8"))
        img_files = DATA / split / "img" / f"{ann.stem}.png"
        truth = normalize(meta.get("description", ""))
        if meta.get("count_lines") == "1" and is_standard(truth) and img_files.exists():
            img = cv2.imdecode(np.fromfile(img_files, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                items.append((img, truth))
    return items


def run(ocr, items, keep):
    """Per condition: counts; for the deployed model also per-character records."""
    stats, chars = {}, []
    for cond, fn in CONDITIONS.items():
        n = exact = one_off = 0
        for img, truth in items:
            res = ocr.predict(fn(img))
            got = normalize(res.text) if res and res.text else ""
            n += 1
            diff = sum(a != b for a, b in zip(got, truth)) if len(got) == len(truth) else 9
            exact += diff == 0
            one_off += diff == 1
            if keep and diff <= 1:
                conf = res.confidence
                if isinstance(conf, (list, tuple, np.ndarray)) and len(conf) >= len(truth):
                    chars.append({"cond": cond, "ok": [a == b for a, b in zip(got, truth)],
                                  "conf": [round(float(c), 6) for c in conf[:len(truth)]]})
        stats[cond] = {"n": n, "exact": exact, "one_off": one_off}
        print(f"  {cond:11} exact {exact}/{n} one_off {one_off}", flush=True)
    return stats, chars


def rule_points(chars):
    """own: confidence at the single wrong position; foreign: confidence of a correctly read digit."""
    own = np.array([r["conf"][r["ok"].index(False)] for r in chars if r["ok"].count(False) == 1])
    foreign = np.array([c for r in chars if all(r["ok"]) for c in r["conf"][2:6]])
    return own, foreign


def at_threshold(own, foreign, tau):
    return {"tau": float(tau), "own_recovered": float(np.mean(own < tau)),
            "foreign_leak": float(np.mean(foreign < tau))}


def features(conf, i):
    """Is the character at position i doubtful? Its confidence, the others, letter or digit."""
    others = conf[:i] + conf[i + 1:]
    logit = lambda p: float(np.log(min(max(p, 1e-6), 1 - 1e-6) / (1 - min(max(p, 1e-6), 1 - 1e-6))))
    return [1.0, logit(conf[i]), logit(min(others)), logit(float(np.mean(others))), float(2 <= i <= 5)]


def logistic(x, y, steps=4000, lr=0.3):
    mu, sd = x.mean(0), x.std(0)
    mu[0], sd[0] = 0.0, 1.0
    sd[sd == 0] = 1.0
    z, w = (x - mu) / sd, np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        w -= lr * (z.T @ (p - y)) / len(y)
    return mu, sd, w


def auc(pos, neg):
    order = np.argsort(np.concatenate([neg, pos]), kind="stable")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    splits = {s: load(s) for s in ("val", "test")}
    print({k: len(v) for k, v in splits.items()}, flush=True)
    out = {"plates": {k: len(v) for k, v in splits.items()}, "models": {}}
    chars = {}
    for name in OCRS:
        ocr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr_model=name).ocr
        print(name, flush=True)
        stats, _ = run(ocr, splits["test"], False)
        out["models"][name] = stats
        if name == OCRS[0]:
            for split in splits:
                chars[split] = run(ocr, splits[split], True)[1]

    own_v, for_v = rule_points(chars["val"])
    own_t, for_t = rule_points(chars["test"])
    out["rule_points"] = {"val": [len(own_v), len(for_v)], "test": [len(own_t), len(for_t)]}
    # thresholds chosen on val for fixed leak budgets, then measured on test
    out["rule"] = []
    for budget in (0.01, 0.02, 0.05, 0.10):
        tau = float(np.quantile(for_v, budget))
        out["rule"].append({"budget_on_val": budget, "val": at_threshold(own_v, for_v, tau),
                            "test": at_threshold(own_t, for_t, tau)})

    # our own small model: logistic regression fitted on val characters
    x = np.array([features(r["conf"], i) for r in chars["val"] for i in range(8)])
    y = np.array([0.0 if ok else 1.0 for r in chars["val"] for ok in r["ok"]])
    mu, sd, w = logistic(x, y)

    def score(conf, i):
        return 1 / (1 + np.exp(-np.clip((np.array(features(conf, i)) - mu) / sd @ w, -30, 30)))

    def doubts(records):
        own = np.array([score(r["conf"], r["ok"].index(False)) for r in records if r["ok"].count(False) == 1])
        foreign = np.array([score(r["conf"], i) for r in records if all(r["ok"]) for i in range(2, 6)])
        return own, foreign

    lv_own, lv_for = doubts(chars["val"])
    lt_own, lt_for = doubts(chars["test"])
    out["logistic"] = {"weights": [float(v) for v in w], "auc_test_logistic": auc(lt_own, lt_for),
                       "auc_test_threshold": auc(-own_t, -for_t), "at_budget": []}
    for budget in (0.01, 0.02, 0.05, 0.10):
        cut = float(np.quantile(lv_for, 1 - budget))
        out["logistic"]["at_budget"].append({"budget_on_val": budget,
                                             "own_recovered_test": float(np.mean(lt_own > cut)),
                                             "foreign_leak_test": float(np.mean(lt_for > cut))})

    (ROOT / "thesis" / "ocr_study_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("rule_points", "rule", "logistic")}, indent=1))


if __name__ == "__main__":
    main()
