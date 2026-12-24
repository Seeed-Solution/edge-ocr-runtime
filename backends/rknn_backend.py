"""Rockchip RKNNLite backend plugin for PP-OCRv3 (RK3576 / RK3588).

Host supplies `librknnrt.so` and staged `rknnlite` at runtime (never baked in).
"""
from __future__ import annotations

import atexit
import os
import threading
from typing import Optional, Tuple

import numpy as np

from backends.base import LetterboxMeta, OcrBackend, OcrBackendError
from core.ppocr_postprocess import DET_INPUT_H, DET_INPUT_W, REC_INPUT_H, REC_INPUT_W, letterbox_rgb, prepare_rec_rgb

# The compose files mount the SoC name here. rknnlite looks for it below
# /proc/device-tree, which Docker's AppArmor profile blocks.
SOC_FILE = "/run/soc-compatible"


class RknnOcrBackend(OcrBackend):
    def __init__(
        self,
        *,
        det_input_size: Tuple[int, int] = (DET_INPUT_W, DET_INPUT_H),
        rec_input_size: Tuple[int, int] = (REC_INPUT_W, REC_INPUT_H),
    ) -> None:
        self._det = None
        self._rec = None
        self._det_w, self._det_h = int(det_input_size[0]), int(det_input_size[1])
        self._rec_w, self._rec_h = int(rec_input_size[0]), int(rec_input_size[1])
        self._lock = threading.Lock()
        self._closed = False

    @property
    def name(self) -> str:
        return "rknn"

    def _load_one(self, path: str, core_mask: int):
        from rknnlite.api import RKNNLite  # deferred vendor import

        if not os.path.isfile(path):
            raise FileNotFoundError(f"RKNN model not found: {path}")
        runner = RKNNLite(verbose=False)
        ret = runner.load_rknn(path)
        if ret != 0:
            raise OcrBackendError(f"load_rknn failed (ret={ret}): {path}")
        ret = runner.init_runtime(core_mask=core_mask)
        if ret != 0:
            runner.release()
            raise OcrBackendError(f"init_runtime failed (ret={ret}): {path}")
        return runner

    def load(self, det_model_path: str, rec_model_path: str) -> None:
        from rknnlite.api import RKNNLite, rknn_runtime

        if os.path.isfile(SOC_FILE):
            rknn_runtime.DEVICE_COMPATIBLE_NODE = SOC_FILE
        core_mask = RKNNLite.NPU_CORE_AUTO
        self._det = self._load_one(det_model_path, core_mask)
        try:
            self._rec = self._load_one(rec_model_path, core_mask)
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def detect_prob_map(self, bgr: np.ndarray) -> Tuple[np.ndarray, LetterboxMeta]:
        if self._det is None:
            raise OcrBackendError("RKNN det runner not loaded")
        rgb, meta = letterbox_rgb(bgr, self._det_w, self._det_h)
        inp = np.ascontiguousarray(np.expand_dims(rgb, 0))
        with self._lock:
            outs = self._det.inference(inputs=[inp], data_format="nhwc")
        if not outs:
            raise OcrBackendError("RKNN det inference returned None")
        return np.asarray(outs[0], dtype=np.float32).reshape(self._det_h, self._det_w), meta

    def recognize_logits(self, rgb_crop: np.ndarray) -> np.ndarray:
        if self._rec is None:
            raise OcrBackendError("RKNN rec runner not loaded")
        strip = prepare_rec_rgb(rgb_crop, self._rec_w, self._rec_h)
        inp = np.ascontiguousarray(np.expand_dims(strip, 0))
        with self._lock:
            outs = self._rec.inference(inputs=[inp], data_format="nhwc")
        if not outs:
            raise OcrBackendError("RKNN rec inference returned None")
        arr = np.asarray(outs[0], dtype=np.float32)
        return arr[0] if arr.ndim == 3 else arr

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr in ("_det", "_rec"):
            runner = getattr(self, attr, None)
            if runner is not None:
                try:
                    runner.release()
                except Exception:
                    pass
                setattr(self, attr, None)
