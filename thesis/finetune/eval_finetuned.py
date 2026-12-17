"""Compare the fine-tuned CCT-XS with the published one on the same test crops and conditions.

Usage (from the project root):
  .venv/Scripts/python.exe -I -X utf8 thesis/finetune/eval_finetuned.py <model.onnx> <plate_config.yaml>
Paired comparison: the same 1739 test crops x 7 conditions for both models; exact McNemar test on the
discordant pairs per condition. Writes thesis/finetune/finetune_results.json.
"""
import json
import logging
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "thesis"))
from anpr.plates import normalize  # noqa: E402
from fast_alpr.default_ocr import DefaultOCR  # noqa: E402
from ocr_study import CONDITIONS, load, run  # noqa: E402

logging.disable(logging.INFO)


def flags(ocr, items):
    out = {}
    for cond, fn in CONDITIONS.items():
        row = []
        for img, truth in items:
            res = ocr.predict(fn(img))
            row.append((normalize(res.text) if res and res.text else "") == truth)
        out[cond] = np.array(row)
    return out


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value: b = only new right, c = only old right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def ms_per_plate(ocr, items, n=300):
    crops = [img for img, _ in items[:n]]
    ocr.predict(crops[0])
    t = time.perf_counter()
    for img in crops:
        ocr.predict(img)
    return 1000 * (time.perf_counter() - t) / len(crops)


def main():
    model, config = sys.argv[1], sys.argv[2]
    test = load("test")
    base = DefaultOCR(hub_ocr_model="cct-xs-v2-global-model", device="cpu")
    ours = DefaultOCR(model_path=model, config_path=config, device="cpu")
    fb, fo = flags(base, test), flags(ours, test)
    out = {"test_plates": len(test), "model": Path(model).name, "conditions": {}}
    for cond in CONDITIONS:
        b = int(np.sum(fo[cond] & ~fb[cond]))
        c = int(np.sum(fb[cond] & ~fo[cond]))
        out["conditions"][cond] = {"base": float(fb[cond].mean()), "ours": float(fo[cond].mean()),
                                   "only_ours_right": b, "only_base_right": c, "mcnemar_p": mcnemar_p(b, c)}
        print(f"{cond:11} base {fb[cond].mean():.3f} ours {fo[cond].mean():.3f}  +{b} -{c}", flush=True)
    out["mean"] = {"base": float(np.mean([v["base"] for v in out["conditions"].values()])),
                   "ours": float(np.mean([v["ours"] for v in out["conditions"].values()]))}
    out["ms_per_plate_pc"] = {"base": ms_per_plate(base, test), "ours": ms_per_plate(ours, test)}

    # The confidence rule for the fine-tuned model: tau* chosen again on val (alpha = 5 %, symmetric foreign
    # cases, the same definition as thesis_numbers.py), then measured on test.
    val = load("val")
    stats_t, chars_t = run(ours, test, True)
    _, chars_v = run(ours, val, True)

    def points(records):
        own = np.array([r["conf"][r["ok"].index(False)] for r in records if r["ok"].count(False) == 1])
        foreign = np.array([c for r in records if all(r["ok"]) for c in r["conf"]])
        return own, foreign

    own_v, for_v = points(chars_v)
    own_t, for_t = points(chars_t)
    tau = float(np.quantile(for_v, 0.05))
    exact = sum(v["exact"] for v in stats_t.values())
    one = sum(v["one_off"] for v in stats_t.values())
    total = sum(v["n"] for v in stats_t.values())
    rec = float(np.mean(own_t < tau))
    out["rule"] = {"tau_5": tau, "own_test": rec, "leak_test": float(np.mean(for_t < tau)),
                   "readings": total, "exact_pct": exact / total, "plain_tolerance_pct": (exact + one) / total,
                   "gated_pct": (exact + rec * one) / total}
    (ROOT / "thesis" / "finetune" / "finetune_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("mean", "ms_per_plate_pc", "rule")}, indent=1))


if __name__ == "__main__":
    main()
