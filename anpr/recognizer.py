"""Plate detector + OCR (fast-alpr, ONNX) with a vote over several frames."""
from collections import defaultdict
from dataclasses import dataclass

import onnxruntime as ort
from fast_alpr import ALPR

from .plates import normalize


@dataclass
class Reading:
    text: str          # normalised plate text, "" if nothing readable
    confidence: float  # 0..1, mean OCR confidence of the chosen text
    votes: int         # how many frames agreed
    frames: int        # how many frames were looked at


def _conf(value) -> float:
    if isinstance(value, (list, tuple)):
        return float(sum(value) / len(value)) if value else 0.0
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return float(value.mean()) if value.size else 0.0
    except ImportError:
        pass
    return float(value or 0.0)


class Recognizer:
    def __init__(self, detector: str, ocr: str, threads: int = 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so2 = ort.SessionOptions()
        so2.intra_op_num_threads = threads
        so2.inter_op_num_threads = 1
        self.alpr = ALPR(
            detector_model=detector,
            detector_sess_options=so,
            detector_providers=["CPUExecutionProvider"],
            ocr_model=ocr,
            ocr_device="cpu",
            ocr_sess_options=so2,
            ocr_providers=["CPUExecutionProvider"],
        )

    def read_frame(self, frame) -> tuple[str, float]:
        """Best plate in one frame: (normalised text, confidence)."""
        best, best_conf = "", 0.0
        for r in self.alpr.predict(frame):
            if r.ocr is None or not r.ocr.text:
                continue
            c = _conf(r.ocr.confidence)
            if c > best_conf:
                best, best_conf = normalize(r.ocr.text), c
        return best, best_conf

    def read(self, frames: list) -> Reading:
        """Vote over frames: the text with the highest summed confidence wins."""
        score: dict[str, float] = defaultdict(float)
        count: dict[str, int] = defaultdict(int)
        for f in frames:
            text, c = self.read_frame(f)
            if text:
                score[text] += c
                count[text] += 1
        if not score:
            return Reading("", 0.0, 0, len(frames))
        text = max(score, key=score.get)
        return Reading(text, score[text] / count[text], count[text], len(frames))
