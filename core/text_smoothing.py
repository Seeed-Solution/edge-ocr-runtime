"""Hides single-frame misreadings without reporting text that is gone.

The previous text is kept only for a line in the same place, for one frame, and
only if that frame is recent. It is kept when the line could not be read, or
when the new reading is less certain and differs by a few characters other than
digits. A changed digit is always published at once: a serial number that
flickers is better than one that is wrong.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from core.ppocr_postprocess import OcrLine, TextBox

MAX_AGE_MS = 1000
MIN_IOU = 0.5


@dataclass
class _Shown:
    box: TextBox
    text: str
    confidence: float  # of the reading that produced `text`
    held: bool


def _iou(a: TextBox, b: TextBox) -> float:
    ax1, ay1 = a.points.min(axis=0)
    ax2, ay2 = a.points.max(axis=0)
    bx1, by1 = b.points.min(axis=0)
    bx2, by2 = b.points.max(axis=0)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0


def _edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (ca != cb))
    return row[-1]


def _digits(text: str) -> str:
    return "".join(c for c in text if c in "0123456789")


def _is_misreading(line: OcrLine, shown: _Shown) -> bool:
    if not line.text:
        return True
    return (
        line.rec_confidence < shown.confidence
        and _digits(line.text) == _digits(shown.text)
        and _edit_distance(line.text, shown.text) <= max(len(line.text), len(shown.text)) // 5
    )


class TextSmoother:
    def __init__(self) -> None:
        self._shown: List[_Shown] = []
        self._ts = 0

    def apply(self, lines: List[OcrLine], timestamp_ms: int) -> None:
        """Replace the text of misread lines. Confidence stays that of this frame."""
        recent = 0 <= timestamp_ms - self._ts <= MAX_AGE_MS
        previous = self._shown if recent else []
        shown = []
        for line in lines:
            before = max(previous, key=lambda p: _iou(line.box, p.box), default=None)
            if (
                before is not None
                and before.text
                and not before.held
                and line.text != before.text
                and _iou(line.box, before.box) >= MIN_IOU
                and _is_misreading(line, before)
            ):
                line.text = before.text
                shown.append(_Shown(line.box, before.text, before.confidence, held=True))
            else:
                shown.append(_Shown(line.box, line.text, line.rec_confidence, held=False))
        self._shown = shown
        self._ts = timestamp_ms
