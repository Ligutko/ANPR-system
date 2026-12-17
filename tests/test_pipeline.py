"""End-to-end on labelled photos: needs the models (downloaded or bundled)."""
import json
from pathlib import Path

import cv2
import pytest

from anpr import config
from anpr.main import Pipeline

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples" / "ua_benchmark"


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    cfg = config.load()
    tmp = tmp_path_factory.mktemp("anpr")
    cfg["data"]["db"] = str(tmp / "test.db")
    cfg["data"]["photos_dir"] = str(tmp / "photos")
    return Pipeline(cfg)


@pytest.mark.skipif(not (SAMPLES / "truth.json").exists(), reason="benchmark samples missing")
def test_listed_plates_green_others_red(pipe):
    truth = json.loads((SAMPLES / "truth.json").read_text(encoding="utf-8"))
    wrong = []
    for name, (plate,) in truth.items():
        img = cv2.imread(str(SAMPLES / name))
        if img is None:
            continue
        r = pipe.check_frames([img])
        expected = "allowed" if plate in pipe.allowed else "denied"
        if r["status"] != expected:
            wrong.append(f"{name}:{plate} expected {expected} got {r['status']} ({r['plate']})")
    assert not wrong, wrong


def test_blank_frame_is_unreadable(pipe):
    import numpy as np
    r = pipe.check_frames([np.zeros((720, 1280, 3), dtype="uint8")])
    assert r["status"] == "unreadable"
