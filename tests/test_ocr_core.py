"""Unit tests for Phase 0.5 shared OCR core + contract validator (positive & negative fixtures)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from backends.base import LetterboxMeta, OcrBackend
from contracts.validator import validate_ocr_payload
from core.pipeline import EdgeOcrPipeline
from core.ppocr_postprocess import DET_INPUT_H, DET_INPUT_W, ctc_greedy_decode, letterbox_rgb, load_dictionary


class FakeOcrBackend(OcrBackend):
    def __init__(self, target_text: str, dict_path: Path) -> None:
        self._dict = load_dictionary(dict_path)
        self._char_to_idx = {ch: idx for idx, ch in enumerate(self._dict) if idx > 0}
        self._target_text = target_text

    @property
    def name(self) -> str:
        return "fake"

    def load(self, det_model_path: str, rec_model_path: str) -> None:
        return None

    def detect_prob_map(self, bgr: np.ndarray):
        _, meta = letterbox_rgb(bgr, DET_INPUT_W, DET_INPUT_H)
        pmap = np.zeros((DET_INPUT_H, DET_INPUT_W), dtype=np.float32)
        pmap[200:250, 120:360] = 0.92
        return pmap, meta

    def recognize_logits(self, rgb_crop: np.ndarray) -> np.ndarray:
        t_steps = 40
        n_cls = len(self._dict)
        probs = np.zeros((t_steps, n_cls), dtype=np.float32)
        probs[:, 0] = 0.99
        step = 1
        for ch in self._target_text:
            idx = self._char_to_idx[ch]
            probs[step, :] = 0.0
            probs[step, idx] = 0.96
            step += 2
        return probs


def test_pipeline_and_contract_positive_and_negative():
    dict_path = Path(__file__).resolve().parents[1] / "dicts" / "en_dict.txt"
    backend = FakeOcrBackend("LOT-2026", dict_path)
    pipe = EdgeOcrPipeline(backend, str(dict_path), device="rk3576-ocr", stream_id="cam1", enhance="clahe")

    frame = np.full((480, 640, 3), 240, dtype=np.uint8)
    payload = pipe.process_frame(frame, timestamp_ms=1734912000000)

    assert validate_ocr_payload(payload) == []
    assert payload["text_count"] == 1
    assert payload["texts"][0]["text"] == "LOT-2026"
    assert payload["texts"][0]["id"] == 0
    assert payload["texts"][0]["slot"] == 0

    # Negative fixtures: validator MUST reject malformed payloads
    bad_extra = copy.deepcopy(payload)
    bad_extra["extra_field"] = 1
    assert validate_ocr_payload(bad_extra)

    bad_count = copy.deepcopy(payload)
    bad_count["text_count"] = 2
    assert validate_ocr_payload(bad_count)

    bad_slot = copy.deepcopy(payload)
    bad_slot["texts"][0]["slot"] = 99
    assert validate_ocr_payload(bad_slot)

    bad_coords = copy.deepcopy(payload)
    bad_coords["texts"][0]["box"][0] = [1.5, 0.2]
    assert validate_ocr_payload(bad_coords)

    bad_nan = copy.deepcopy(payload)
    bad_nan["inference_time_ms"]["total"] = float("nan")
    assert validate_ocr_payload(bad_nan)
