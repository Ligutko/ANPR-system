"""Export a trained .keras OCR model to ONNX on Windows (library export, one patch).

Usage: KERAS_BACKEND=tensorflow .venv-train/Scripts/python.exe -I -X utf8 thesis/finetune/export_onnx.py \
           <best.keras> <plate_config.yaml> <save_dir>
Why the patch: the library writes through NamedTemporaryFile(delete=True), which Windows does not let tf2onnx
reopen. Everything else (ONNX conversion, onnxslim, the Keras-vs-ONNX check) is the library's own code.
The PyTorch backend cannot export this model (torch.onnx fails on the blur-pooling convolution).
"""
import functools
import os
import sys
import tempfile

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import fast_plate_ocr.cli.export as ex  # noqa: E402

ex.NamedTemporaryFile = functools.partial(tempfile.NamedTemporaryFile, delete=False)

if __name__ == "__main__":
    model, config, save_dir = sys.argv[1:4]
    ex.export.main(["--model", model, "--format", "onnx", "--plate-config-file", config, "--save-dir", save_dir],
                   standalone_mode=True)
