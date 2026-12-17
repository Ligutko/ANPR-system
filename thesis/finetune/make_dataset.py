"""Build fast_plate_ocr training CSVs from the AUTO.RIA UA OCR archive (CC BY 4.0, ARS Online OU).

Usage (from the project root):
  .venv/Scripts/python.exe -I -X utf8 thesis/finetune/make_dataset.py <archive.zip>

What it does:
  * takes train/ crops of one-line plates whose label fits the model alphabet (<= 10 characters);
    labels with symbols outside the alphabet are rejected, never stripped;
  * drops every train crop whose plate number also occurs in our val or test parts
    (the same car photographed twice would otherwise leak into the comparison);
  * copies the crops under ASCII names (cv2.imread in the training code fails on Cyrillic names on Windows)
    into data_public/ua_ocr_2025/ft/{train,val}/ and writes ft/train.csv and ft/val.csv
    (columns image_path, plate_text, plate_region).
The archive is untrusted data: entry names are never used as output paths.
"""
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from anpr.plates import CYR_TO_LAT, normalize  # noqa: E402

DATA = ROOT / "data_public" / "ua_ocr_2025"
FT = DATA / "ft"
FIT = re.compile(r"^[0-9A-Z]{1,10}$")
REGION = "Ukraine"


def plate_ok(meta):
    """Label of a one-line plate, or None."""
    raw = re.sub(r"[\s\-]", "", (meta.get("description") or "").translate(CYR_TO_LAT).upper())
    if meta.get("count_lines") != "1" or not FIT.match(raw):
        return None
    return normalize(raw)


def train_label(meta, png):
    """Train part: count_lines is mostly missing and `size` is sometimes swapped, so a one-line plate is
    recognised by the real aspect ratio from the PNG header (>= 2.5); synthetic images are skipped."""
    if str(meta.get("count_lines")) == "2" or str(meta.get("is_generated")) == "1":
        return None
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    if not h or w / h < 2.5:
        return None
    raw = re.sub(r"[\s\-]", "", (meta.get("description") or "").translate(CYR_TO_LAT).upper())
    return normalize(raw) if FIT.match(raw) else None


def write_csv(name, rows):
    with open(FT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "plate_text", "plate_region"])
        w.writerows((p, t, REGION) for p, t in rows)


def local_split(split, copy_to=None):
    """(relative image path, label) of our extracted val/test part; optionally copy under ASCII names."""
    rows = []
    for ann in sorted((DATA / split / "ann").glob("*.json")):
        text = plate_ok(json.loads(ann.read_text(encoding="utf-8")))
        img = DATA / split / "img" / f"{ann.stem}.png"
        if text and img.exists():
            if copy_to:
                dst = FT / copy_to / f"{len(rows):06d}.png"
                if not dst.exists():
                    dst.write_bytes(img.read_bytes())
                rows.append((f"{copy_to}/{dst.name}", text))
            else:
                rows.append((str(img), text))
    return rows


def main():
    archive = Path(sys.argv[1])
    for d in ("train", "val"):
        (FT / d).mkdir(parents=True, exist_ok=True)
    held_out = {t for split in ("val", "test") for _, t in local_split(split)}
    val_rows = local_split("val", copy_to="val")
    write_csv("val", val_rows)

    z = zipfile.ZipFile(archive)
    names = z.namelist()
    anns = sorted(n for n in names if "/train/ann/" in n and n.endswith(".json"))
    imgs = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0]: n for n in names if "/train/img/" in n and not n.endswith("/")}
    rows, skipped = [], {"no_image": 0, "not_fit": 0, "in_val_or_test": 0}
    for i, n in enumerate(anns):
        stem = n.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if stem not in imgs:
            skipped["no_image"] += 1
            continue
        png = z.read(imgs[stem])
        text = train_label(json.loads(z.read(n).decode("utf-8")), png)
        if not text:
            skipped["not_fit"] += 1
        elif text in held_out:
            skipped["in_val_or_test"] += 1
        else:
            dst = FT / "train" / f"{len(rows):06d}.png"
            dst.write_bytes(png)
            rows.append((f"train/{dst.name}", text))
        if i % 10000 == 0:
            print(f"  {i}/{len(anns)} kept {len(rows)}", flush=True)
    write_csv("train", rows)
    summary = {"train_annotations": len(anns), "train_kept": len(rows), "skipped": skipped,
               "val_rows": len(val_rows), "held_out_plate_numbers": len(held_out)}
    (FT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
