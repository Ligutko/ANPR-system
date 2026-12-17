"""Check that the published Keras weights really load into the model built from the configs.

Usage: KERAS_BACKEND=torch .venv-train/Scripts/python.exe -I -X utf8 thesis/finetune/check_weights.py [model.keras]
Compares per-slot probabilities of the Keras model with the published ONNX model on 50 val crops.
A model with random weights (the broken variant, --random) must fail the same check.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from fast_plate_ocr.core.process import resize_image  # noqa: E402
from fast_plate_ocr.train.model.config import load_plate_config_from_yaml  # noqa: E402
from fast_plate_ocr.train.model.model_builders import build_model  # noqa: E402
from fast_plate_ocr.train.model.model_schema import load_model_config_from_yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data_public" / "keras_base"
ONNX = ROOT / "models" / "cache" / "fast-plate-ocr" / "cct-xs-v2-global-model" / "cct_xs_v2_global.onnx"


def main():
    random = "--random" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    weights = Path(args[0]) if args else BASE / "cct_xs_v2_global.keras"
    plate_cfg = load_plate_config_from_yaml(BASE / "cct_xs_v2_global_plate_config.yaml")
    model = build_model(load_model_config_from_yaml(BASE / "cct_xs_v2_global_model_config.yaml"),
                        plate_cfg, enable_region_head=True)
    if not random:
        model.load_weights(weights, skip_mismatch=True)
    imgs = sorted((ROOT / "data_public" / "ua_ocr_2025" / "val" / "img").glob("*.png"))[:50]
    def load(p):  # cv2.imread fails on Cyrillic file names under Windows
        bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        return resize_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 64, 128, image_color_mode="rgb",
                            keep_aspect_ratio=False, interpolation_method="linear")

    x = np.stack([load(p) for p in imgs])
    k = model.predict(x, verbose=0)
    k_plate = np.asarray(k["plate"] if isinstance(k, dict) else k[0]).reshape(len(x), 10, -1)
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    o = sess.run(None, {sess.get_inputs()[0].name: x.astype(np.uint8)})
    names = [out.name for out in sess.get_outputs()]
    o_plate = np.asarray(o[names.index(next(n for n in names if "plate" in n))] if any("plate" in n for n in names)
                         else o[0]).reshape(len(x), 10, -1)
    diff = float(np.abs(k_plate - o_plate).max())
    same = float(np.mean(k_plate.argmax(-1) == o_plate.argmax(-1)))
    print(f"weights={'random' if random else weights.name}  max|dp|={diff:.5f}  same argmax={same:.4f}")
    ok = diff < 1e-2 and same > 0.999
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
