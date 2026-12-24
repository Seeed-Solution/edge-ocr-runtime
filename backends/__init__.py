"""Pluggable OCR backend registry."""
from __future__ import annotations

from typing import Optional, Tuple

from backends.base import LetterboxMeta, OcrBackend, OcrBackendError


def create_backend(
    name: str,
    *,
    det_input_size: Optional[Tuple[int, int]] = None,
    rec_input_size: Optional[Tuple[int, int]] = None,
) -> OcrBackend:
    key = (name or "").strip().lower()
    kwargs = {}
    if det_input_size is not None:
        kwargs["det_input_size"] = det_input_size
    if rec_input_size is not None:
        kwargs["rec_input_size"] = rec_input_size
    if key == "rknn":
        from backends.rknn_backend import RknnOcrBackend

        return RknnOcrBackend(**kwargs)
    if key in ("tensorrt", "trt", "jetson"):
        from backends.trt_backend import TensorRtOcrBackend

        return TensorRtOcrBackend(**kwargs)
    raise ValueError(f"Unsupported OCR backend {name!r}; expected 'rknn' or 'tensorrt'")


__all__ = ["LetterboxMeta", "OcrBackend", "OcrBackendError", "create_backend"]
