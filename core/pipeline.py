"""Hardware-agnostic PP-OCRv3 pipeline (Phase 0.5 shared core).

Consumes ONLY the abstract `OcrBackend` interface (`detect_prob_map` +
`recognize_logits`) and produces validated v1.0.0 OCR payloads.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from backends.base import OcrBackend
from contracts.validator import validate_ocr_payload
from core.ppocr_postprocess import (
    OcrLine,
    crop_text_region_rgb,
    ctc_greedy_decode,
    decode_dbnet,
    load_dictionary,
    sort_boxes_reading_order,
)


class EdgeOcrPipeline:
    """Shared two-stage PP-OCRv3 orchestration with contract validation."""

    def __init__(
        self,
        backend: OcrBackend,
        dict_path: str,
        *,
        device: str,
        stream_id: str,
        enhance: str = "none",
        det_threshold: float = 0.3,
        box_threshold: float = 0.5,
        min_box_size: int = 3,
        min_rec_confidence: float = 0.25,
        max_boxes: int = 10,
    ) -> None:
        self.backend = backend
        self.dictionary = load_dictionary(dict_path)
        self.device = device
        self.stream_id = stream_id
        self.enhance = enhance
        self.det_threshold = det_threshold
        self.box_threshold = box_threshold
        self.min_box_size = min_box_size
        self.min_rec_confidence = min_rec_confidence
        self.max_boxes = max_boxes
        self._frame_id = 0
        self._prev_lines: List[OcrLine] = []

    def process_frame(self, bgr: np.ndarray, *, timestamp_ms: int | None = None) -> Dict[str, Any]:
        h, w = bgr.shape[:2]
        ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
        self._frame_id += 1

        t0 = time.perf_counter()
        prob_map, meta = self.backend.detect_prob_map(bgr)
        boxes = decode_dbnet(
            prob_map,
            meta,
            det_threshold=self.det_threshold,
            box_threshold=self.box_threshold,
            min_box_size=self.min_box_size,
        )
        t1 = time.perf_counter()

        if self.max_boxes > 0 and len(boxes) > self.max_boxes:
            boxes = sorted(boxes, key=lambda b: b.score, reverse=True)[: self.max_boxes]
        boxes = sort_boxes_reading_order(boxes)

        lines: List[OcrLine] = []
        t2 = time.perf_counter()
        for box in boxes:
            crop = crop_text_region_rgb(bgr, box, enhance=self.enhance)
            if crop is None:
                continue
            logits = self.backend.recognize_logits(crop)
            text, rec_conf = ctc_greedy_decode(logits, self.dictionary)
            if rec_conf < self.min_rec_confidence:
                text = ""
            lines.append(
                OcrLine(
                    box=box,
                    text=text,
                    rec_confidence=rec_conf,
                    det_confidence=box.score,
                )
            )
        t3 = time.perf_counter()

        # Text hysteresis matching ppocr-reader C++
        if self._prev_lines and len(self._prev_lines) == len(lines):
            for cur, prev in zip(lines, self._prev_lines):
                if prev.text and cur.text and cur.text != prev.text:
                    if cur.rec_confidence < prev.rec_confidence + 0.1:
                        cur.text = prev.text
                        cur.rec_confidence = prev.rec_confidence
                elif prev.text and not cur.text and prev.rec_confidence >= 0.3:
                    cur.text = prev.text
                    cur.rec_confidence = prev.rec_confidence * 0.95
        self._prev_lines = lines

        det_ms = round((t1 - t0) * 1000.0, 1)
        rec_ms = round((t3 - t2) * 1000.0, 1)
        total_ms = round((t3 - t0) * 1000.0, 1)

        inv_w = 1.0 / float(max(1, w))
        inv_h = 1.0 / float(max(1, h))
        texts_payload = []
        for idx, line in enumerate(lines):
            norm_box = [
                [
                    round(min(1.0, max(0.0, float(pt[0]) * inv_w)), 4),
                    round(min(1.0, max(0.0, float(pt[1]) * inv_h)), 4),
                ]
                for pt in line.box.points
            ]
            texts_payload.append(
                {
                    "id": idx,
                    "slot": idx,
                    "box": norm_box,
                    "text": line.text,
                    "confidence": round(min(1.0, max(0.0, line.rec_confidence)), 3),
                    "det_confidence": round(min(1.0, max(0.0, line.det_confidence)), 3),
                }
            )

        payload: Dict[str, Any] = {
            "type": "ocr",
            "version": "1.0.0",
            "device": self.device,
            "stream_id": self.stream_id,
            "timestamp": ts,
            "frame_id": self._frame_id,
            "inference_time_ms": {
                "detection": det_ms,
                "recognition": rec_ms,
                "total": total_ms,
            },
            "text_count": len(texts_payload),
            "frame_width": int(w),
            "frame_height": int(h),
            "texts": texts_payload,
        }
        errs = validate_ocr_payload(payload)
        if errs:
            raise ValueError(f"OCR payload failed contract validation: {errs}")
        return payload
