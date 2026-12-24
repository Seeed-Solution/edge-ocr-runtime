"""Zero-dependency contract validator for Edge OCR MQTT payloads.

Enforces Phase 0.6 rules:
  1. One batched JSON message per inference cycle (never per-box messages).
  2. Bounded within-frame index (`slot` == `id` == 0..len(texts)-1).
  3. Normalized [0, 1] 4-point polygon coordinates (`box`).
  4. Exact field set and finite numeric values (no NaN/Inf).
"""
from __future__ import annotations

import math
from typing import Any


REQUIRED_TOP_KEYS = frozenset(
    {
        "type",
        "version",
        "device",
        "stream_id",
        "timestamp",
        "frame_id",
        "inference_time_ms",
        "text_count",
        "frame_width",
        "frame_height",
        "texts",
    }
)

REQUIRED_TIMING_KEYS = frozenset({"detection", "recognition", "total"})
REQUIRED_TEXT_KEYS = frozenset({"id", "slot", "box", "text", "confidence", "det_confidence"})


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_ocr_payload(payload: Any) -> list[str]:
    """Return a list of violation messages (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload must be a JSON object"]

    keys = set(payload.keys())
    missing = REQUIRED_TOP_KEYS - keys
    extra = keys - REQUIRED_TOP_KEYS
    if missing:
        errors.append(f"missing top-level keys: {sorted(missing)}")
    if extra:
        errors.append(f"unexpected top-level keys: {sorted(extra)}")
    if errors:
        return errors

    if payload["type"] != "ocr":
        errors.append(f"type must be 'ocr', got {payload['type']!r}")
    if payload["version"] != "1.0.0":
        errors.append(f"version must be '1.0.0', got {payload['version']!r}")
    for field in ("device", "stream_id"):
        val = payload[field]
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{field} must be a non-empty string")
    for field in ("timestamp", "frame_id", "text_count"):
        val = payload[field]
        if not _is_int(val) or val < 0:
            errors.append(f"{field} must be an integer >= 0")
    for field in ("frame_width", "frame_height"):
        val = payload[field]
        if not _is_int(val) or val < 1:
            errors.append(f"{field} must be an integer >= 1")

    timings = payload["inference_time_ms"]
    if not isinstance(timings, dict) or set(timings.keys()) != REQUIRED_TIMING_KEYS:
        errors.append("inference_time_ms must have exact keys detection, recognition, total")
    else:
        for k in REQUIRED_TIMING_KEYS:
            if not _is_num(timings[k]) or float(timings[k]) < 0.0:
                errors.append(f"inference_time_ms.{k} must be a finite number >= 0")

    texts = payload["texts"]
    if not isinstance(texts, list):
        errors.append("texts must be a list")
        return errors

    if _is_int(payload["text_count"]) and payload["text_count"] != len(texts):
        errors.append(f"text_count ({payload['text_count']}) != len(texts) ({len(texts)})")

    for idx, item in enumerate(texts):
        if not isinstance(item, dict):
            errors.append(f"texts[{idx}] must be an object")
            continue
        ikeys = set(item.keys())
        if ikeys != REQUIRED_TEXT_KEYS:
            errors.append(f"texts[{idx}] keys mismatch: got {sorted(ikeys)}")
            continue
        if not _is_int(item["id"]) or item["id"] != idx:
            errors.append(f"texts[{idx}].id must equal within-frame index {idx}")
        if not _is_int(item["slot"]) or item["slot"] != idx:
            errors.append(f"texts[{idx}].slot must equal within-frame index {idx}")
        if not isinstance(item["text"], str):
            errors.append(f"texts[{idx}].text must be a string")
        for cf in ("confidence", "det_confidence"):
            if not _is_num(item[cf]) or not (0.0 <= float(item[cf]) <= 1.0):
                errors.append(f"texts[{idx}].{cf} must be in [0.0, 1.0]")
        box = item["box"]
        if not isinstance(box, list) or len(box) != 4:
            errors.append(f"texts[{idx}].box must have 4 [x, y] points")
        else:
            for pi, pt in enumerate(box):
                if (
                    not isinstance(pt, list)
                    or len(pt) != 2
                    or not _is_num(pt[0])
                    or not _is_num(pt[1])
                    or not (0.0 <= float(pt[0]) <= 1.0)
                    or not (0.0 <= float(pt[1]) <= 1.0)
                ):
                    errors.append(f"texts[{idx}].box[{pi}] must be normalized [x, y] in [0.0, 1.0]")

    return errors
