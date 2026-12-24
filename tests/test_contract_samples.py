"""Run the standard samples in contracts/samples through the shared pipeline."""
import json
from pathlib import Path

import numpy as np
import pytest

from backends.base import OcrBackend
from contracts.validator import validate_ocr_payload
from core.pipeline import EdgeOcrPipeline
from core.ppocr_postprocess import letterbox_rgb, load_dictionary

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "contracts" / "samples").glob("*.json"))


class SampleBackend(OcrBackend):
    """Returns the model outputs described by a sample."""

    name = "sample"

    def __init__(self, sample):
        self.sample = sample
        self.dictionary = load_dictionary(ROOT / "dicts" / sample["dictionary"])
        self.pending = list(sample["recognition"])

    def load(self, det_model_path, rec_model_path):
        pass

    def detect_prob_map(self, bgr):
        width, height = self.sample["detector_input"]
        _, meta = letterbox_rgb(bgr, width, height)
        prob_map = np.zeros((height, width), dtype=np.float32)
        for region in self.sample["regions"]:
            left, top, right, bottom = region["rect"]
            prob_map[top:bottom, left:right] = region["probability"]
        return prob_map, meta

    def recognize_logits(self, rgb_crop):
        line = self.pending.pop(0)
        # One step per character, with a blank (class 0) between characters.
        probs = np.zeros((2 * len(line["text"]), len(self.dictionary)), dtype=np.float32)
        probs[1::2, 0] = 1.0
        for i, char in enumerate(line["text"]):
            probs[2 * i, self.dictionary.index(char)] = line["probability"]
        return probs


def run(sample):
    backend = SampleBackend(sample)
    pipeline = EdgeOcrPipeline(
        backend, ROOT / "dicts" / sample["dictionary"], device="sample", stream_id="cam1"
    )
    frame = np.zeros((sample["frame"]["height"], sample["frame"]["width"], 3), dtype=np.uint8)
    payload = pipeline.process_frame(frame, timestamp_ms=0)
    assert not backend.pending, "a recognition result was not used"
    return payload


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_sample(path):
    sample = json.loads(path.read_text(encoding="utf-8"))
    payload = run(sample)
    assert validate_ocr_payload(payload) == []

    expected, tolerance = sample["expected"]["texts"], sample["tolerance"]
    assert [t["text"] for t in payload["texts"]] == [t["text"] for t in expected]
    for got, want in zip(payload["texts"], expected):
        np.testing.assert_allclose(got["box"], want["box"], atol=tolerance["box"])
        for key in ("confidence", "det_confidence"):
            assert got[key] == pytest.approx(want[key], abs=tolerance["confidence"])
