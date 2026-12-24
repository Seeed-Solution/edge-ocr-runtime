"""Shared PP-OCRv3 preprocessing/postprocessing (hardware-agnostic, pure NumPy + OpenCV).

Mirrors `ppocr-reader` C++ (`text_detector.cpp`, `text_recognizer.cpp`, `ocr_pipeline.cpp`):
  - Letterbox resize to 480x480 with gray(128) padding
  - DBNet binary mask -> contours -> minAreaRect -> unclipPolygon -> TL/TR/BR/BL ordering
  - Perspective crop with 12% vertical / 6% horizontal padding + vertical text rotation
  - Image enhancement: none | clahe | gray | adaptive
  - Recognizer resize: H=48, proportional W clamped to 320, right-padded with gray(128)
  - CTC greedy decode with PaddleOCR dict layout: [blank, char1..charN, space]
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from backends.base import LetterboxMeta

DET_INPUT_W = 480
DET_INPUT_H = 480
REC_INPUT_W = 320
REC_INPUT_H = 48


@dataclass
class TextBox:
    points: np.ndarray  # shape (4, 2) float32 in original image coords: TL, TR, BR, BL
    score: float


@dataclass
class OcrLine:
    box: TextBox
    text: str
    rec_confidence: float
    det_confidence: float


def letterbox_rgb(bgr: np.ndarray, target_w: int = DET_INPUT_W, target_h: int = DET_INPUT_H) -> Tuple[np.ndarray, LetterboxMeta]:
    """Letterbox BGR image to RGB uint8 `(target_h, target_w, 3)` with gray(128) padding."""
    orig_h, orig_w = bgr.shape[:2]
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(orig_w * scale))
    new_h = max(1, int(orig_h * scale))
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2

    interp = cv2.INTER_AREA if new_w < orig_w else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    canvas = np.full((target_h, target_w, 3), 128, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = rgb
    meta = LetterboxMeta(
        orig_w=orig_w,
        orig_h=orig_h,
        input_w=target_w,
        input_h=target_h,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
    )
    return np.ascontiguousarray(canvas), meta


def prepare_rec_rgb(rgb_crop: np.ndarray, target_w: int = REC_INPUT_W, target_h: int = REC_INPUT_H) -> np.ndarray:
    """Resize RGB text crop to H=48, proportional W<=320, right-padded with gray(128)."""
    h, w = rgb_crop.shape[:2]
    ratio = target_h / float(max(1, h))
    new_w = max(1, min(target_w, int(w * ratio)))
    upscale = target_h / float(max(1, h))
    interp = cv2.INTER_AREA if new_w < w else (cv2.INTER_CUBIC if upscale > 1.2 else cv2.INTER_LINEAR)
    resized = cv2.resize(rgb_crop, (new_w, target_h), interpolation=interp)
    canvas = np.full((target_h, target_w, 3), 128, dtype=np.uint8)
    canvas[:, :new_w] = resized
    return np.ascontiguousarray(canvas)


def order_box_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise starting from top-left (smallest x+y)."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    angles = np.arctan2(arr[:, 1] - cy, arr[:, 0] - cx)
    arr = arr[np.argsort(angles)]
    tl_idx = int(np.argmin(arr[:, 0] + arr[:, 1]))
    ordered = np.roll(arr, -tl_idx, axis=0)
    v1 = ordered[1] - ordered[0]
    v2 = ordered[2] - ordered[1]
    if float(v1[0] * v2[1] - v1[1] * v2[0]) < 0.0:
        ordered[[1, 3]] = ordered[[3, 1]]
    return ordered.astype(np.float32)


def unclip_quad(pts: np.ndarray, unclip_ratio: float = 2.0) -> np.ndarray:
    """Expand a 4-point polygon outward along edge normals by area*ratio/perimeter."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2).copy()
    signed_area = 0.0
    perimeter = 0.0
    for i in range(4):
        j = (i + 1) % 4
        signed_area += float(p[i, 0] * p[j, 1] - p[j, 0] * p[i, 1])
        perimeter += math.hypot(float(p[j, 0] - p[i, 0]), float(p[j, 1] - p[i, 1]))
    area = abs(signed_area) * 0.5
    if perimeter < 1e-6:
        return p
    dist = area * unclip_ratio / perimeter
    normal_sign = 1.0 if signed_area > 0 else -1.0

    normals = np.zeros((4, 2), dtype=np.float32)
    edge_pts = np.zeros((4, 2), dtype=np.float32)
    for i in range(4):
        j = (i + 1) % 4
        ex = float(p[j, 0] - p[i, 0])
        ey = float(p[j, 1] - p[i, 1])
        elen = max(1e-6, math.hypot(ex, ey))
        nx = normal_sign * ey / elen
        ny = normal_sign * (-ex) / elen
        normals[i] = (nx, ny)
        edge_pts[i] = ((p[i, 0] + p[j, 0]) * 0.5 + nx * dist, (p[i, 1] + p[j, 1]) * 0.5 + ny * dist)

    out = np.zeros((4, 2), dtype=np.float32)
    for i in range(4):
        prev = (i + 3) % 4
        d1 = p[(prev + 1) % 4] - p[prev]
        d2 = p[(i + 1) % 4] - p[i]
        denom = float(d1[0] * d2[1] - d1[1] * d2[0])
        if abs(denom) < 1e-6:
            out[i] = p[i] + normals[i] * dist
        else:
            dp = edge_pts[i] - edge_pts[prev]
            t = float(dp[0] * d2[1] - dp[1] * d2[0]) / denom
            out[i] = edge_pts[prev] + t * d1
    return out


def decode_dbnet(
    prob_map: np.ndarray,
    meta: LetterboxMeta,
    *,
    det_threshold: float = 0.3,
    box_threshold: float = 0.5,
    unclip_ratio: float = 2.0,
    min_box_size: int = 3,
) -> List[TextBox]:
    """Decode DBNet 2D probability map into image-space ordered TextBoxes."""
    pmap = np.asarray(prob_map, dtype=np.float32)
    if pmap.ndim > 2:
        pmap = pmap.reshape(pmap.shape[-2], pmap.shape[-1])
    out_h, out_w = pmap.shape

    binary_u8 = (pmap > det_threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    sx = meta.input_w / float(out_w)
    sy = meta.input_h / float(out_h)
    boxes: List[TextBox] = []

    for contour in contours:
        if len(contour) < 3:
            continue
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if min(rw, rh) < min_box_size or max(rw, rh) < min_box_size:
            continue
        mask = np.zeros((out_h, out_w), dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        score = float(cv2.mean(pmap, mask=mask)[0])
        if score < box_threshold:
            continue
        corners = cv2.boxPoints(rect).astype(np.float32)
        corners[:, 0] *= sx
        corners[:, 1] *= sy
        corners = unclip_quad(corners, unclip_ratio)
        corners[:, 0] = np.clip((corners[:, 0] - meta.pad_left) / meta.scale, 0.0, float(meta.orig_w))
        corners[:, 1] = np.clip((corners[:, 1] - meta.pad_top) / meta.scale, 0.0, float(meta.orig_h))
        boxes.append(TextBox(points=order_box_tl_tr_br_bl(corners), score=min(1.0, max(0.0, score))))

    return boxes


def sort_boxes_reading_order(boxes: List[TextBox]) -> List[TextBox]:
    """Sort boxes top-to-bottom, left-to-right (20px row bucket)."""
    if not boxes:
        return []
    keyed = sorted(boxes, key=lambda b: (float(b.points[:, 1].min()), float(b.points[:, 0].min())))
    rows: List[List[TextBox]] = []
    for box in keyed:
        y_min = float(box.points[:, 1].min())
        if not rows or abs(y_min - float(rows[-1][0].points[:, 1].min())) >= 20.0:
            rows.append([box])
        else:
            rows[-1].append(box)
    ordered: List[TextBox] = []
    for row in rows:
        row.sort(key=lambda b: float(b.points[:, 0].min()))
        ordered.extend(row)
    return ordered


def enhance_rgb_crop(rgb: np.ndarray, mode: str) -> np.ndarray:
    """Apply optional OCR contrast enhancement: none | clahe | gray | adaptive."""
    eff = (mode or "none").lower().strip()
    if eff == "adaptive":
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        eff = "gray" if float(hsv[:, :, 1].mean()) > 30.0 else "clahe"

    if eff == "none":
        return rgb
    if eff == "gray":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif eff == "clahe":
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    else:
        return rgb

    blurred = cv2.GaussianBlur(out, (0, 0), 1.5)
    return cv2.addWeighted(out, 1.5, blurred, -0.5, 0)


def crop_text_region_rgb(bgr: np.ndarray, box: TextBox, enhance: str = "none") -> np.ndarray | None:
    """Perspective-warp and enhance one text quad into an RGB uint8 strip."""
    h_img, w_img = bgr.shape[:2]
    src = box.points.astype(np.float32).copy()
    w_top = float(np.linalg.norm(src[1] - src[0]))
    w_bot = float(np.linalg.norm(src[2] - src[3]))
    h_left = float(np.linalg.norm(src[3] - src[0]))
    h_right = float(np.linalg.norm(src[2] - src[1]))
    base_w = max(w_top, w_bot)
    base_h = max(h_left, h_right)
    if base_w < 2.0 or base_h < 2.0:
        return None

    pad_v = base_h * 0.12
    pad_h = base_w * 0.06
    mid_top = (src[0] + src[1]) * 0.5
    mid_bot = (src[2] + src[3]) * 0.5
    v_axis = mid_bot - mid_top
    v_len = float(np.linalg.norm(v_axis))
    if v_len > 1e-6:
        v_axis /= v_len
    h_axis = src[1] - src[0]
    h_len = float(np.linalg.norm(h_axis))
    if h_len > 1e-6:
        h_axis /= h_len

    src[0] += -v_axis * pad_v - h_axis * pad_h
    src[1] += -v_axis * pad_v + h_axis * pad_h
    src[2] += v_axis * pad_v + h_axis * pad_h
    src[3] += v_axis * pad_v - h_axis * pad_h
    src[:, 0] = np.clip(src[:, 0], 0.0, float(w_img - 1))
    src[:, 1] = np.clip(src[:, 1], 0.0, float(h_img - 1))

    out_w = max(2, int(base_w + 2 * pad_h))
    out_h = max(2, int(base_h + 2 * pad_v))
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    warped_bgr = cv2.warpPerspective(bgr, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if out_h > out_w * 1.5:
        warped_bgr = cv2.rotate(warped_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    return enhance_rgb_crop(warped_rgb, enhance)


def load_dictionary(dict_path: str | Path) -> List[str]:
    """Load PaddleOCR character dictionary: [blank, line1..lineN, space]."""
    chars = [""]
    with open(dict_path, "r", encoding="utf-8") as fh:
        for line in fh:
            chars.append(line.rstrip("\r\n"))
    chars.append(" ")
    return chars


def ctc_greedy_decode(probs: np.ndarray, dictionary: Sequence[str]) -> Tuple[str, float]:
    """Greedy CTC decoding matching PP-OCRv3 (`blank_idx == 0`)."""
    arr = np.asarray(probs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) recognition output, got shape {arr.shape}")

    indices = np.argmax(arr, axis=-1)
    scores = np.max(arr, axis=-1)
    chars: List[str] = []
    conf_sum = 0.0
    prev = 0
    dict_len = len(dictionary)

    for idx, sc in zip(indices.tolist(), scores.tolist()):
        if idx != 0 and idx != prev and 0 <= idx < dict_len:
            chars.append(dictionary[idx])
            conf_sum += float(sc)
        prev = idx

    if not chars:
        return "", 0.0
    mean_conf = conf_sum / len(chars)
    return "".join(chars), min(1.0, max(0.0, mean_conf))
