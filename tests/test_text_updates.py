"""Text that changes on screen has to change in the output."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import core.pipeline as pipeline
from core.ppocr_postprocess import TextBox

DICT = Path(__file__).resolve().parents[1] / "dicts" / "en_dict.txt"
TOP, MIDDLE, BOTTOM = 100, 200, 300


class Screen:
    """Feeds the pipeline scripted lines of (y, text, confidence)."""

    def __init__(self, monkeypatch, period_ms=500):
        self.now, self.period, self.lines = 0, period_ms, []
        monkeypatch.setattr(pipeline, "decode_dbnet", lambda *_a, **_k: [self._box(y) for y, _, _ in self.lines])
        monkeypatch.setattr(pipeline, "crop_text_region_rgb", lambda _img, box, **_k: box)
        monkeypatch.setattr(pipeline, "ctc_greedy_decode", lambda box, _d: next(
            (t, c) for y, t, c in self.lines if y == box.points[0][1]))
        self.pipe = pipeline.EdgeOcrPipeline(self, str(DICT), device="d", stream_id="s")

    @staticmethod
    def _box(y):
        return TextBox(points=np.array([[50, y], [350, y], [350, y + 30], [50, y + 30]], np.float32), score=0.9)

    def detect_prob_map(self, _bgr):
        return None, None

    def recognize_logits(self, crop):
        return crop

    def show(self, *lines, after_ms=None):
        self.now += self.period if after_ms is None else after_ms
        self.lines = list(lines)
        frame = np.zeros((480, 640, 3), np.uint8)
        return self.pipe.process_frame(frame, timestamp_ms=self.now)["texts"]


def texts(result):
    return [t["text"] for t in result]


@pytest.fixture
def screen(monkeypatch):
    return Screen(monkeypatch)


def test_new_screen_with_the_same_number_of_lines(screen):
    screen.show((TOP, "ORDER-88412-REV", 0.95), (MIDDLE, "LOT 7741-B", 0.95))
    out = screen.show((TOP, "VIN LSVAA4182E", 0.80), (MIDDLE, "CHECK PASSED", 0.80))
    assert texts(out) == ["VIN LSVAA4182E", "CHECK PASSED"]
    assert [t["confidence"] for t in out] == [0.8, 0.8]


def test_lines_that_move_keep_their_own_text(screen):
    screen.show((TOP, "TEMP HIGH ALARM", 0.95), (MIDDLE, "TEMP HIGH ALERT", 0.95))
    out = screen.show((MIDDLE, "TEMP HIGH ALARM", 0.85), (BOTTOM, "TEMP HIGH ALERT", 0.85))
    out = screen.show((MIDDLE, "TEMP HIGH ALARM", 0.85), (BOTTOM, "TEMP HIGH ALERT", 0.85))
    assert texts(out) == ["TEMP HIGH ALARM", "TEMP HIGH ALERT"]


def test_text_is_not_carried_to_another_position(screen):
    screen.show((TOP, "CONVEYOR STOPPED", 0.95))
    assert texts(screen.show((BOTTOM, "CONVEYOR STOPPEO", 0.60))) == ["CONVEYOR STOPPEO"]


def test_changed_digit_is_published_at_once(screen):
    screen.show((TOP, "SN20261224-0031", 0.95))
    out = screen.show((TOP, "SN20261224-0032", 0.70))
    assert texts(out) == ["SN20261224-0032"]
    assert out[0]["confidence"] == 0.7


def test_changed_letter_is_published_by_the_second_frame(screen):
    screen.show((TOP, "BATCH CODE ABCDEF", 0.95))
    screen.show((TOP, "BATCH CODE ABCDEG", 0.70))
    assert texts(screen.show((TOP, "BATCH CODE ABCDEG", 0.70))) == ["BATCH CODE ABCDEG"]


def test_single_misread_frame_is_smoothed(screen):
    screen.show((TOP, "CONVEYOR RUNNING", 0.95))
    out = screen.show((TOP, "CONVEYOR RUNNlNG", 0.60))
    assert texts(out) == ["CONVEYOR RUNNING"]
    assert out[0]["confidence"] == 0.6  # what this frame supports, not the old value
    assert texts(screen.show((TOP, "CONVEYOR RUNNING", 0.95))) == ["CONVEYOR RUNNING"]


def test_readings_that_keep_changing_are_never_frozen(screen):
    screen.show((TOP, "CONVEYOR RUNNING", 0.95))
    screen.show((TOP, "CONVEYOR RUNNlNG", 0.60))
    assert texts(screen.show((TOP, "CONVEYOR RUNNIMG", 0.60))) == ["CONVEYOR RUNNIMG"]


def test_unreadable_text_is_kept_for_one_frame_only(screen):
    screen.show((TOP, "CONVEYOR RUNNING", 0.95))
    assert texts(screen.show((TOP, "", 0.1))) == ["CONVEYOR RUNNING"]
    for _ in range(3):
        assert texts(screen.show((TOP, "", 0.1))) == [""]


def test_nothing_is_kept_across_a_gap(screen):
    screen.show((TOP, "CONVEYOR RUNNING", 0.95))
    assert texts(screen.show((TOP, "", 0.1), after_ms=30_000)) == [""]
    screen.show((TOP, "CONVEYOR RUNNING", 0.95))
    assert texts(screen.show((TOP, "CONVEYOR RUNNlNG", 0.60), after_ms=30_000)) == ["CONVEYOR RUNNlNG"]


def test_text_that_disappears_is_not_reported(screen):
    screen.show((TOP, "CONVEYOR RUNNING", 0.95), (MIDDLE, "LINE A", 0.95))
    assert texts(screen.show((MIDDLE, "LINE A", 0.95))) == ["LINE A"]


def test_smoothing_works_when_another_line_appears(screen):
    screen.show((MIDDLE, "CONVEYOR RUNNING", 0.95))
    out = screen.show((TOP, "LINE A", 0.95), (MIDDLE, "CONVEYOR RUNNlNG", 0.60))
    assert texts(out) == ["LINE A", "CONVEYOR RUNNING"]
