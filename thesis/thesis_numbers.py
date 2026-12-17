"""Every number of the thesis in one JSON: thesis/thesis_numbers.json.

Usage (from the project root): .venv/Scripts/python.exe -X utf8 thesis/thesis_numbers.py
Inputs: thesis/ocr_study_results.json, thesis/system_study_results.json (made by ocr_study.py and system_study.py)
and the OCR crops in data_public/ua_ocr_2025 (re-read here for the per-character confidences and the curves).
Independent checks: AUC by the rank formula and by direct pair counting; plain tolerance recovers every one-error
reading by definition (checked through anpr.plates.match).
"""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from fast_alpr import ALPR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "thesis"))
from anpr.plates import match  # noqa: E402
from ocr_study import CONDITIONS, OCRS, auc, features, load, logistic, rule_points, run  # noqa: E402

logging.disable(logging.INFO)
BOARD = {  # measured on the Orange Pi Zero 2W, logs of 2026-12-04/05 (VAULT/10-Architecture/Recognition pipeline.md)
    "s_per_frame": 0.5, "shot_s_min": 1.0, "shot_s_max": 2.1, "frames_per_shot": 3, "autostart_s": 150,
}
SHORT = {"cct-xs-v2-global-model": "CCT-XS", "cct-s-v2-global-model": "CCT-S",
         "global-plates-mobile-vit-v2-model": "MobileViT (глобальна)",
         "european-plates-mobile-vit-v2-model": "MobileViT (європейська)"}


def pct(a, b):
    return round(100.0 * a / b, 1)


def auc_pairs(pos, neg):
    """Direct count over all pairs (ties count one half), in chunks."""
    neg = np.sort(neg)
    less = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - less
    return float((less + 0.5 * equal).sum() / (len(pos) * len(neg)))


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def curve(own, foreign, higher_is_doubt):
    """Share of own one-error plates recovered vs share of foreign plates let in, over all cut points."""
    cuts = np.unique(np.concatenate([own, foreign]))
    cuts = cuts[np.linspace(0, len(cuts) - 1, 400).astype(int)]
    pts = []
    for c in cuts:
        if higher_is_doubt:
            pts.append((float(np.mean(foreign > c)), float(np.mean(own > c))))
        else:
            pts.append((float(np.mean(foreign < c)), float(np.mean(own < c))))
    return sorted(pts)


def main():
    ocr = json.loads((ROOT / "thesis" / "ocr_study_results.json").read_text(encoding="utf-8"))
    sysr = json.loads((ROOT / "thesis" / "system_study_results.json").read_text(encoding="utf-8"))
    out = {"board": BOARD, "data": {"ocr_val": ocr["plates"]["val"], "ocr_test": ocr["plates"]["test"],
                                    "conditions": len(CONDITIONS), "full_photos": sysr["images"]}}

    # Table 1: OCR models on the test part, 7 conditions
    n = ocr["plates"]["test"]
    table1 = {}
    splits = {"test": load("test")}
    crops = [img for img, _ in splits["test"][:300]]
    for name in OCRS:
        s = ocr["models"][name]
        total = sum(v["exact"] for v in s.values())
        model = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr_model=name).ocr
        model.predict(crops[0])
        t0 = time.perf_counter()
        for c in crops:
            model.predict(c)
        ms = 1000 * (time.perf_counter() - t0) / len(crops)
        table1[SHORT[name]] = {"clean": pct(s["clean"]["exact"], n), "blur5": pct(s["blur 5%"]["exact"], n),
                               "width48": pct(s["width 48px"]["exact"], n), "rot10": pct(s["rotate 10"]["exact"], n),
                               "mean": pct(total, n * len(s)), "ms_pc": round(ms, 1)}
    out["table1"] = table1

    # Deployed OCR model: system-level effect of the decision rule (test, all conditions)
    s = ocr["models"][OCRS[0]]
    exact = sum(v["exact"] for v in s.values())
    one = sum(v["one_off"] for v in s.values())
    total = n * len(s)
    out["rule_system"] = {"readings": total, "exact": exact, "one_off": one,
                          "exact_pct": pct(exact, total), "plain_tolerance_pct": pct(exact + one, total)}
    assert match("AB1234CE", {"AB1234CB"}, 1)[0] == "allowed"  # plain tolerance accepts any one-character error

    # Per-character confidences again. Rule tables are recomputed here with SYMMETRIC foreign cases:
    # a foreign plate differs from a listed one in ANY of the 8 positions (letters too), read correctly.
    splits["val"] = load("val")
    model = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", ocr_model=OCRS[0]).ocr
    chars = {k: run(model, v, True)[1] for k, v in splits.items()}

    def points(records):
        own = np.array([r["conf"][r["ok"].index(False)] for r in records if r["ok"].count(False) == 1])
        foreign = np.array([c for r in records if all(r["ok"]) for c in r["conf"]])
        return own, foreign

    own_v, for_v = points(chars["val"])
    own_t, for_t = points(chars["test"])
    right_v = [c for r in chars["val"] for ok, c in zip(r["ok"], r["conf"]) if ok]
    wrong_v = [c for r in chars["val"] for ok, c in zip(r["ok"], r["conf"]) if not ok]
    out["conf"] = {"right_median_val": round(float(np.median(right_v)), 4), "wrong_median_val": round(float(np.median(wrong_v)), 2),
                   "right_n_val": len(right_v), "wrong_n_val": len(wrong_v)}
    out["rule_points"] = {"val": [len(own_v), len(for_v)], "test": [len(own_t), len(for_t)]}

    x = np.array([features(r["conf"], i) for r in chars["val"] for i in range(8)])
    y = np.array([0.0 if ok else 1.0 for r in chars["val"] for ok in r["ok"]])
    mu, sd, w = logistic(x, y)

    def score(conf, i):
        return float(1 / (1 + np.exp(-np.clip((np.array(features(conf, i)) - mu) / sd @ w, -30, 30))))

    def lpoints(records):
        own = np.array([score(r["conf"], r["ok"].index(False)) for r in records if r["ok"].count(False) == 1])
        foreign = np.array([score(r["conf"], i) for r in records if all(r["ok"]) for i in range(8)])
        return own, foreign

    lo_v, lf_v = lpoints(chars["val"])
    lo, lf = lpoints(chars["test"])
    out["table2"] = []
    for b in (0.01, 0.02, 0.05, 0.10):
        tau = float(np.quantile(for_v, b))          # threshold rule: tau* = alpha-quantile on val
        cut = float(np.quantile(lf_v, 1 - b))       # logistic rule: cut on val
        row = {"budget": round(100 * b), "tau": round(tau, 4),
               "thr_own": round(100 * float(np.mean(own_t < tau)), 1), "thr_leak": round(100 * float(np.mean(for_t < tau)), 1),
               "log_own": round(100 * float(np.mean(lo > cut)), 1), "log_leak": round(100 * float(np.mean(lf > cut)), 1)}
        out["table2"].append(row)
    r5 = next(r for r in out["table2"] if r["budget"] == 5)
    out["tau_5"] = round(r5["tau"], 3)
    out["weights_std"] = [round(float(v), 2) for v in w]
    out["auc"] = {"threshold_rank": round(auc(-own_t, -for_t), 4), "threshold_pairs": round(auc_pairs(-own_t, -for_t), 4),
                  "logistic_rank": round(auc(lo, lf), 4), "logistic_pairs": round(auc_pairs(lo, lf), 4)}
    out["curves"] = {"threshold": curve(own_t, for_t, False), "logistic": curve(lo, lf, True)}
    out["rule_system"]["gated_thr_pct"] = pct(exact + r5["thr_own"] / 100 * one, total)
    out["rule_system"]["gated_log_pct"] = pct(exact + r5["log_own"] / 100 * one, total)

    # Whole system on full photos (detector + OCR + rule)
    sysn = {}
    for det, r in sysr["results"].items():
        sysn[det] = {"ms_pc": round(r["ms_per_frame"], 1)}
        for scale, st in r["by_scale"].items():
            key = {"1.0": "x1", "0.5": "x2", "0.33": "x3"}[scale]
            n_ = st["with_text"]
            sysn[det][key] = {"plates": n_, "gated": st["gated"], "gated_pct": pct(st["gated"], n_),
                              "found_pct": pct(st["found"], st["boxes"]), "boxes": st["boxes"],
                              "parts": {"lost_detector": n_ - st["text_found"], "not_admitted": st["text_found"] - st["gated"],
                                        "exact": st["norm_exact"], "by_rule": st["gated"] - st["norm_exact"]},
                              "wilson95": [round(100 * v, 1) for v in wilson(st["gated"], n_)]}
    out["system"] = sysn
    out["tau_system"] = round(sysr["tau"], 3)
    out["finetune"] = finetune_numbers()

    (ROOT / "thesis" / "thesis_numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=1, ensure_ascii=False))


COND_KEYS = {"clean": "clean", "blur 3%": "blur3", "blur 5%": "blur5", "width 64px": "width64",
             "width 48px": "width48", "rotate 5": "rot5", "rotate 10": "rot10"}


def finetune_numbers():
    """Fine-tuned CCT-XS vs the published one (thesis/finetune/*.json made by make_dataset.py, eval_finetuned.py)."""
    res_file = ROOT / "thesis" / "finetune" / "finetune_results.json"
    if not res_file.exists():
        return None
    res = json.loads(res_file.read_text(encoding="utf-8"))
    data = json.loads((ROOT / "data_public" / "ua_ocr_2025" / "ft" / "summary.json").read_text(encoding="utf-8"))
    hp = json.loads((ROOT / "thesis" / "finetune" / "used_run.json").read_text(encoding="utf-8"))
    conds = {COND_KEYS[c]: {"base": round(100 * v["base"], 1), "ours": round(100 * v["ours"], 1),
                            "gain_pp": round(100 * (v["ours"] - v["base"]), 1),
                            "only_ours": v["only_ours_right"], "only_base": v["only_base_right"],
                            "p": float(f"{v['mcnemar_p']:.2g}")} for c, v in res["conditions"].items()}
    return {"train_crops": data["train_kept"], "removed_same_number": data["skipped"]["in_val_or_test"],
            "unique_numbers": hp.get("unique_numbers"), "epochs_run": hp["epochs_run"], "best_epoch": hp["best_epoch"],
            "lr": hp["lr"], "batch": hp["batch"], "minutes": hp["minutes"],
            "val_acc_base": round(hp["val_acc_base"], 1), "val_acc_ours": round(hp["val_acc_ours"], 1),
            "conditions": conds, "mean_base": round(100 * res["mean"]["base"], 1),
            "mean_ours": round(100 * res["mean"]["ours"], 1),
            "ms_pc_base": round(res["ms_per_plate_pc"]["base"], 1), "ms_pc_ours": round(res["ms_per_plate_pc"]["ours"], 1),
            "significant_conditions": sum(v["mcnemar_p"] < 0.001 for v in res["conditions"].values()),
            "rule": {"tau_5": round(res["rule"]["tau_5"], 3), "own": round(100 * res["rule"]["own_test"], 1),
                     "leak": round(100 * res["rule"]["leak_test"], 1), "exact_pct": round(100 * res["rule"]["exact_pct"], 1),
                     "plain_tolerance_pct": round(100 * res["rule"]["plain_tolerance_pct"], 1),
                     "gated_pct": round(100 * res["rule"]["gated_pct"], 1)},
            "system": system_finetuned()}


def system_finetuned():
    """Full photos with the fine-tuned OCR (system_study.py <onnx> <config> <tau>): admitted own cars per scale."""
    f = ROOT / "thesis" / "system_study_results_finetuned.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for det, v in r["results"].items():
        out[det] = {"ms_pc": round(v["ms_per_frame"], 1)}
        for scale, st in v["by_scale"].items():
            key = {"1.0": "x1", "0.5": "x2", "0.33": "x3"}[scale]
            out[det][key] = {"gated": st["gated"], "exact": st["norm_exact"], "plates": st["with_text"],
                             "gated_pct": pct(st["gated"], st["with_text"]),
                             "wilson95": [round(100 * x, 1) for x in wilson(st["gated"], st["with_text"])]}
    return out


if __name__ == "__main__":
    if "--merge-finetune" in sys.argv:  # update only the fine-tuning block, keep every other number as it is
        path = ROOT / "thesis" / "thesis_numbers.json"
        nums = json.loads(path.read_text(encoding="utf-8"))
        nums["finetune"] = finetune_numbers()
        path.write_text(json.dumps(nums, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(nums["finetune"], indent=1, ensure_ascii=False))
    else:
        main()
