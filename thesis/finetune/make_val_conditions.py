"""Validation set for choosing the best epoch: our val crops under the same 7 shooting conditions.

Usage (from the project root): .venv/Scripts/python.exe -I -X utf8 thesis/finetune/make_val_conditions.py
Clean val accuracy is near its ceiling (about 6 errors in 1615), so it cannot tell epochs apart; the conditions
(thesis/ocr_study.py CONDITIONS) applied to val give a criterion that measures robustness. Test is not touched.
Writes data_public/ua_ocr_2025/ft/valc/NNNNNN.png and ft/valc.csv.
"""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "thesis"))
from ocr_study import CONDITIONS, load  # noqa: E402

FT = ROOT / "data_public" / "ua_ocr_2025" / "ft"


def main():
    out = FT / "valc"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for img, truth in load("val"):
        for fn in CONDITIONS.values():
            name = f"{len(rows):06d}.png"
            cv2.imwrite(str(out / name), fn(img))
            rows.append((f"valc/{name}", truth, "Ukraine"))
    with open(FT / "valc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "plate_text", "plate_region"])
        w.writerows(rows)
    print(len(rows), "val crops under", len(CONDITIONS), "conditions")


if __name__ == "__main__":
    main()
