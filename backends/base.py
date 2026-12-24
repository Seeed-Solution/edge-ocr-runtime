"""Abstract pluggable OCR backend interface (Phase 0.5 boundary).

Backends implement ONLY two hardware-specific inference operations:
  1. `detect_prob_map(bgr) -> (prob_map_2d, LetterboxMeta)`
  2. `recognize_logits(rgb_crop) -> logits_2d (T, C)`

All DBNet contour/unclip decoding, perspective cropping, image enhancement,
CTC greedy decoding, reading-order sorting, hysteresis, MQTT publishing, and
HTTP commissioning preview live in the shared `core/` layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import numpy as np


class OcrBackendError(RuntimeError):
    """Raised on unrecoverable accelerator backend failure."""


@dataclass(frozen=True)
class LetterboxMeta:
    orig_w: int
    orig_h: int
    input_w: int
    input_h: int
    scale: float
    pad_left: int
    pad_top: int


class OcrBackend(ABC):
    """Hardware-abstract PP-OCRv3 inference backend (RKNN / TensorRT / ONNX)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier: 'rknn' | 'tensorrt' | 'onnx'."""

    @abstractmethod
    def load(self, det_model_path: str, rec_model_path: str) -> None:
        """Load compiled detection and recognition models."""

    @abstractmethod
    def detect_prob_map(self, bgr: np.ndarray) -> Tuple[np.ndarray, LetterboxMeta]:
        """Run DBNet detection and return `(prob_map_hw_float32, LetterboxMeta)`."""

    @abstractmethod
    def recognize_logits(self, rgb_crop: np.ndarray) -> np.ndarray:
        """Run PP-OCRv3 recognition on an RGB crop and return `(T, C)` float32 probs/logits."""

    def close(self) -> None:
        """Release accelerator resources. Idempotent."""
        return None
