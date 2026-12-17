"""Write the training augmentation pipeline (Albumentations YAML) for fine-tuning CCT-XS.

Usage: .venv-train/Scripts/python.exe -X utf8 thesis/finetune/make_augmentation.py
Base: the library default RGB pipeline. Changes, all aimed at what a barrier camera sees:
  * rotation fills the border by replicating edge pixels (a detector crop has surroundings, not black);
  * stronger motion blur (kernel 3-9 px at 128 px input width) and more often;
  * stronger loss of resolution (down to 35 % of the input width) and more often.
The evaluation conditions in thesis/ocr_study.py use fixed parameters; training uses random ranges.
"""
from pathlib import Path

import albumentations as A
import cv2

OUT = Path(__file__).resolve().parent / "augmentation.yaml"

pipeline = A.Compose([
    A.Affine(translate_percent=(-0.02, 0.02), scale=(0.85, 1.10), rotate=(-12, 12),
             border_mode=cv2.BORDER_REPLICATE, shear=(0.0, 0.0), p=0.65),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
    A.OneOf([
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.7),
        A.RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=0.3),
    ], p=0.25),
    A.RandomGamma(gamma_limit=(90, 110), p=0.15),
    A.ToGray(p=0.05),
    A.Downscale(scale_range=(0.35, 0.95),
                interpolation_pair={"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}, p=0.3),
    A.OneOf([
        A.MotionBlur(blur_limit=(3, 9), p=0.7),
        A.GaussianBlur(sigma_limit=(0.2, 0.8), p=0.3),
    ], p=0.35),
    A.OneOf([
        A.GaussNoise(std_range=(0.01, 0.03), p=0.4),
        A.ImageCompression(quality_range=(50, 90), p=0.6),
    ], p=0.25),
    A.OneOf([
        A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(1, 5), hole_width_range=(1, 5), p=0.5),
        A.PixelDropout(dropout_prob=0.02, p=0.5),
    ], p=0.15),
])

A.save(pipeline, str(OUT), data_format="yaml")
print("written", OUT)
