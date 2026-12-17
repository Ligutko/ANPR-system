"""Summarise one fine-tuning run into thesis/finetune/used_run.json.

Usage (from the project root): .venv/Scripts/python.exe -I -X utf8 thesis/finetune/summarize_run.py <run_dir>
Reads the run's training_log.csv and hyper_params.json; minutes = from the run folder's first file to last.keras;
val accuracy (val crops under the 7 conditions, the epoch-selection criterion) is measured for the published and the fine-tuned ONNX model with the same code.
"""
import csv
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "thesis"))
from anpr.plates import normalize  # noqa: E402
from fast_alpr.default_ocr import DefaultOCR  # noqa: E402
from ocr_study import CONDITIONS, load  # noqa: E402

logging.disable(logging.INFO)


def val_acc(ocr, items):
    """Mean exact accuracy over the 7 conditions on val (the epoch-selection criterion)."""
    ok = n = 0
    for fn in CONDITIONS.values():
        for img, truth in items:
            res = ocr.predict(fn(img))
            ok += (normalize(res.text) if res and res.text else "") == truth
            n += 1
    return round(100 * ok / n, 2)


def main():
    run = Path(sys.argv[1])
    log = list(csv.DictReader(open(run / "training_log.csv", encoding="utf-8")))
    hp = json.loads((run / "hyper_params.json").read_text(encoding="utf-8"))
    accs = [float(r["val_plate_acc"]) for r in log]
    start = min(p.stat().st_mtime for p in run.iterdir() if p.suffix in (".yaml", ".json"))
    minutes = ((run / "last.keras").stat().st_mtime - start) / 60
    train_csv = ROOT / "data_public" / "ua_ocr_2025" / "ft" / "train.csv"
    unique = len({r["plate_text"] for r in csv.DictReader(open(train_csv, encoding="utf-8"))})
    val = load("val")
    base = DefaultOCR(hub_ocr_model="cct-xs-v2-global-model", device="cpu")
    ours = DefaultOCR(model_path=str(run / "best.onnx"), config_path=str(run / "plate_config.yaml"), device="cpu")
    out = {"run": run.name, "epochs_run": len(log), "best_epoch": accs.index(max(accs)) + 1,
           "val_plate_acc_by_epoch": [round(a, 4) for a in accs], "lr": float(hp["lr"]), "batch": int(hp["batch_size"]),
           "minutes": round(minutes, 1), "unique_numbers": unique,
           "val_acc_base": val_acc(base, val), "val_acc_ours": val_acc(ours, val)}
    (ROOT / "thesis" / "finetune" / "used_run.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
